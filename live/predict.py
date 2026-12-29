"""Predicts where the fires burning now in western and southern Türkiye may be tomorrow.

    python live/predict.py                    fires seen by the MODIS satellites on the last complete day
    python live/predict.py --at 36.93 31.47   an imaginary fire at this place, to try the script

Every run except the imaginary ones is also saved in live/log/, so that live/score.py can check it later.
GitHub runs this once a day, see .github/workflows/pages.yml.
The result is written to demo/live.js and appears at the top of the list in the map (demo/index.html).
Needs data/turkiye_static.npz (notebook 04) and models/turkiye/ (notebook 05). No account or key is needed.
RESEARCH ONLY: do not use this during a real fire.
"""
import argparse
import base64
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from satellite import download, fire_pixels, load_static, observed_day

ROOT = Path(__file__).resolve().parent.parent
WEATHER = "https://api.open-meteo.com/v1/forecast"
# On 41 fire days in Türkiye (2022-2025), ERA5-Land wind was 0.91 times the wind of Open-Meteo (median).
# The model was trained on ERA5-Land wind times wind_ratio, so the wind here needs both factors.
OPEN_METEO_TO_ERA5 = 0.91
SIZE, GRID = 64, 4        # the weather is asked at GRID x GRID points of a tile, about 20 km apart as in training


def tiles(fires, shape):
    """Top left corners of tiles that together cover all fire pixels."""
    left = list(map(tuple, fires))
    while left:
        near = [p for p in left if max(abs(p[0] - left[0][0]), abs(p[1] - left[0][1])) <= 20]
        centre = np.mean(near, axis=0).round().astype(int)
        corner = np.clip(centre - SIZE // 2, 0, np.array(shape) - SIZE)
        inside = [p for p in left if all(0 <= p[i] - corner[i] < SIZE for i in (0, 1))]
        yield int(corner[0]), int(corner[1])
        left = [p for p in left if p not in inside]


def enlarge(values):
    """From GRID x GRID points to the 64 x 64 pixels of a tile, bilinear."""
    return tf.image.resize(np.array(values, "float32").reshape(GRID, GRID, 1), (SIZE, SIZE)).numpy()[..., 0]


def weather(north, west, step, today):
    """Median weather of the day before and today, and the weather of tomorrow, in the units of the training data.

    today is the day the fires were seen, which is yesterday when GitHub starts the run after midnight.
    """
    offsets = (np.arange(GRID) + 0.5) * SIZE / GRID * step
    points = [(north - a, west + b) for a in offsets for b in offsets]
    url = (f"{WEATHER}?latitude={','.join(f'{p[0]:.3f}' for p in points)}&longitude={','.join(f'{p[1]:.3f}' for p in points)}"
           "&hourly=temperature_2m,dew_point_2m,surface_pressure,wind_speed_10m,wind_direction_10m,precipitation"
           f"&wind_speed_unit=ms&timezone=UTC&start_date={today - timedelta(1)}&end_date={today + timedelta(1)}")
    days = []
    for answer in json.loads(download(url)):
        h = {k: np.array(v, float).reshape(3, 24) for k, v in answer["hourly"].items() if k != "time"}
        if any(np.isnan(v).any() for v in h.values()):
            raise RuntimeError("the weather service left out some hours")    # would silently become average weather
        e = 611.2 * np.exp(17.67 * h["dew_point_2m"].mean(1) / (h["dew_point_2m"].mean(1) + 243.5))
        p = h["surface_pressure"].mean(1) * 100
        a = np.radians(h["wind_direction_10m"])
        east, north_ = (-np.sin(a) * h["wind_speed_10m"]).mean(1), (-np.cos(a) * h["wind_speed_10m"]).mean(1)
        days.append({"tmmn": h["temperature_2m"].min(1) + 273.15, "tmmx": h["temperature_2m"].max(1) + 273.15,
                     "sph": 0.622 * e / (p - 0.378 * e), "pr": h["precipitation"].sum(1), "vs": h["wind_speed_10m"].mean(1),
                     "th": np.degrees(np.arctan2(-east, -north_)) % 360})
    before = {k: enlarge([np.median(d[k][:2]) for d in days]) for k in days[0] if k != "th"}
    after = {k: enlarge([d[k][2] for d in days]) for k in days[0] if k != "th"}
    # Directions cannot be averaged as numbers (359 and 1), so their sine and cosine are enlarged
    for out, pick in ((before, 1), (after, 2)):
        a = np.radians([d["th"][pick] for d in days])
        out["th"] = np.degrees(np.arctan2(enlarge(np.sin(a)), enlarge(np.cos(a)))) % 360
    return before, after


def model_input(static, corner, burning, before, after, month, config):
    """The same layers, order and scaling as in notebook 05."""
    r, c = corner
    cut = lambda name: np.where(static[name][r:r + SIZE, c:c + SIZE] > -9999, static[name][r:r + SIZE, c:c + SIZE], np.nan).astype("float32")
    land = cut("landcover")
    raw = {**before, "elevation": np.nan_to_num(cut("elevation")), "population": np.nan_to_num(cut("population")),
           "NDVI": cut(f"NDVI_{month}"), "pdsi": np.full((SIZE, SIZE), np.nan), "erc": np.full((SIZE, SIZE), np.nan)}

    def scale(values, name):
        low, high, mean, std = config["stats"][name]
        return (np.clip(values, low, high) - mean) / std

    def vector(w):
        a, speed = np.radians(w["th"]), np.clip(w["vs"], 0, 10) / 5
        return [-np.sin(a) * speed, -np.cos(a) * speed]

    x = [scale(raw[name], name) for name in config["stats"]] + vector(before) + [burning, np.zeros_like(burning)]
    x += vector(after) + [scale(after["vs"], "vs"), scale(after["tmmx"], "tmmx"), scale(after["sph"], "sph")]
    x += [land <= 5, (land >= 6) & (land <= 9), land == 10, (land == 12) | (land == 14), land == 17, np.zeros_like(burning)]
    return np.nan_to_num(np.stack(x, -1).astype("float32"))[None, ..., :config["channels"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--at", nargs=2, type=float, metavar=("LAT", "LON"), help="imaginary fire at this place")
    args = parser.parse_args()

    static = load_static()
    now = datetime.now(timezone.utc)
    today = now.date() if args.at else observed_day(now)
    if args.at:
        r, c = int((static["north"] - args.at[0]) / static["step"]), int((args.at[1] - static["west"]) / static["step"])
        if not (0 <= r < static["elevation"].shape[0] and 0 <= c < static["elevation"].shape[1]):
            parser.error("this place is outside the map (35.8-40.2 N, 26-37 E)")
        fires = np.array([(r + a, c + b) for a in (0, 1) for b in (0, 1, 2)])
    else:
        days = fire_pixels(static, "48h", min_confidence=30)
        if str(today) not in days:
            raise SystemExit(f"the satellite file has no data for {today}: this does not mean that nothing burns")
        fires = days[str(today)]
        fires = fires[static["landcover"][fires[:, 0], fires[:, 1]] <= 10]    # natural vegetation only
    print(f"{len(fires)} burning pixels on {today}")

    config = json.load(open(ROOT / "models/turkiye/config.json"))
    models = [tf.keras.models.load_model(ROOT / f"models/turkiye/model_{i}.keras", compile=False) for i in (1, 2, 3)] if len(fires) else []
    live = []
    for corner in tiles(fires, static["elevation"].shape):
        burning = np.zeros((SIZE, SIZE), "float32")
        for r, c in fires - np.array(corner):
            if 0 <= r < SIZE and 0 <= c < SIZE:
                burning[r, c] = 1
        north, west = static["north"] - corner[0] * static["step"], static["west"] + corner[1] * static["step"]
        before, after = weather(north, west, static["step"], today)
        wind = after["vs"].mean()
        for w in (before, after):
            w["vs"] = w["vs"] * OPEN_METEO_TO_ERA5 * config["wind_ratio"]
        x = model_input(static, corner, burning, before, after, today.month, config)
        score = np.mean([tf.sigmoid(m(x, training=False)[0, ..., 0]).numpy() for m in models], axis=0)
        t = config["threshold"]
        shown = np.where(score < t, score / t * 0.5, 0.5 + (score - t) / (1 - t) * 0.5)
        span = SIZE * static["step"]
        live.append({"lat": round(north - span / 2, 2), "lon": round(west + span / 2, 2), "imaginary": bool(args.at), "corner": corner, "days": [{
            "target": (today + timedelta(1)).isoformat(), "bounds": [[north - span, west], [north, west + span]],
            "today": np.flatnonzero(burning).tolist(), "score": base64.b64encode(np.round(shown * 255).astype("uint8").tobytes()).decode()}]})
        print(f"{live[-1]['lat']} N, {live[-1]['lon']} E: {int(burning.sum())} pixels burning, {int((score > t).sum())} predicted for tomorrow, "
              f"wind tomorrow {wind:.1f} m/s")
    made = now.isoformat(timespec="minutes")
    (ROOT / "demo/live.js").write_text(f"window.LIVE = {json.dumps(live)};\nwindow.LIVE_MADE = {json.dumps(made)};\n")
    if not args.at:
        log = ROOT / f"live/log/{today + timedelta(1)}.json"
        log.parent.mkdir(exist_ok=True)
        log.write_text(json.dumps({"made": made, "target": str(today + timedelta(1)), "fires": live}))
        print(f"Saved in live/log/{log.name}")
    print("Written to demo/live.js" if live else "No fires on the map right now.")


if __name__ == "__main__":
    main()
