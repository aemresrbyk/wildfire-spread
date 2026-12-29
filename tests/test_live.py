"""Tests of live/: no internet, models or data needed.

    python tests/test_live.py    # prints "ok"
"""
import base64
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "live"))
import numpy as np  # noqa: E402
import predict  # noqa: E402
import satellite  # noqa: E402
import score  # noqa: E402

STEP = 1000 / 111319.49
HEADER = "latitude,longitude,acq_date,confidence\n"


def small_map(size=200):
    rng, shape = np.random.default_rng(0), (size, size)
    static = {"north": 40.2, "west": 26.0, "step": STEP, "elevation": rng.integers(0, 3000, shape),
              "population": rng.integers(0, 500, shape), "landcover": rng.integers(1, 18, shape)}
    return {**static, **{f"NDVI_{m}": rng.integers(-2000, 9000, shape) for m in range(1, 13)}}


def at(static, r, c):
    return f"{static['north'] - (r + .5) * STEP},{static['west'] + (c + .5) * STEP}"


def test_day():
    """Runs that really happened: planned for 18:40, started between 22:22 and 02:03."""
    day = lambda text: str(satellite.observed_day(datetime.fromisoformat(text + "+00:00")))
    assert day("2026-12-25T18:40") == day("2026-12-25T23:10") == day("2026-12-26T02:03") == "2026-12-25"
    assert day("2026-12-26T14:59") == "2026-12-25" and day("2026-12-26T15:00") == "2026-12-26"


def test_fire_pixels(static):
    satellite.download = lambda url: HEADER + "\n".join([
        f"{at(static, 5, 7)},2026-08-01,80", f"{at(static, 5, 7)},2026-08-01,90", f"{at(static, 6, 7)},2026-08-01,20",
        f"{at(static, 9, 9)},2026-08-02,70", "0,0,2026-08-03,99"])
    days = satellite.fire_pixels(static, "48h", min_confidence=30)
    assert days["2026-08-01"].tolist() == [[5, 7]] and days["2026-08-02"].tolist() == [[9, 9]]
    assert days["2026-08-03"].shape == (0, 2), "a day with data but without a fire here"


def test_download():
    calls = []

    def broken(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise TimeoutError
        return io.BytesIO(b"text")
    old, satellite.urllib.request.urlopen = satellite.urllib.request.urlopen, broken
    try:
        assert satellite.download("x", waits=(0, 0)) == "text" and len(calls) == 3
        calls[:] = []
        try:
            satellite.download("x", waits=(0,))
            raise AssertionError("must give up")
        except TimeoutError:
            pass
    finally:
        satellite.urllib.request.urlopen = old


def test_tiles():
    rng = np.random.default_rng(1)
    for _ in range(50):
        fires = np.unique(rng.integers(0, 200, (rng.integers(1, 60), 2)), axis=0)
        corners = list(predict.tiles(fires, (200, 200)))
        assert all(0 <= r <= 136 and 0 <= c <= 136 for r, c in corners)
        assert all(any(0 <= f[0] - r < 64 and 0 <= f[1] - c < 64 for r, c in corners) for f in fires)


def fake_weather(wind_from, hole=False):
    def answer(url):
        assert "start_date=2026-07-30&end_date=2026-08-01" in url
        hours = {"temperature_2m": 30.0, "dew_point_2m": 10.0, "surface_pressure": 950.0, "wind_speed_10m": 5.0,
                 "wind_direction_10m": wind_from, "precipitation": 0.5}
        hourly = {"time": [], **{k: [v] * 72 for k, v in hours.items()}}
        if hole:
            hourly["temperature_2m"][3] = None
        return json.dumps([{"hourly": hourly}] * 16)
    return answer


def test_weather():
    predict.download = fake_weather(350.0)
    before, after = predict.weather(38.0, 30.0, STEP, date(2026, 7, 31))
    for w in (before, after):
        assert np.allclose(w["tmmx"], 303.15) and np.allclose(w["pr"], 12) and np.allclose(w["vs"], 5)
        assert np.allclose(w["th"], 350, atol=.01)
        assert np.allclose(w["sph"], .00807, atol=1e-4)      # 10 °C dew point at 950 hPa
    predict.download = fake_weather(350.0, hole=True)
    try:
        predict.weather(38.0, 30.0, STEP, date(2026, 7, 31))
        raise AssertionError("missing hours must be an error")
    except RuntimeError:
        pass


def test_same_input_as_training(static):
    """The function prepare() of notebook 05 and model_input() must build the same layers."""
    cells = json.loads((ROOT / "notebooks/05_test_in_turkiye.ipynb").read_text())["cells"]
    source = next(s for s in ("".join(c["source"]) for c in cells) if "def prepare(" in s)
    stats = {"elevation": (0, 3141, 657, 649), "vs": (0, 10, 3.9, 1.4), "tmmn": (253.2, 298.9, 281.1, 9), "tmmx": (253.2, 315.1, 295.2, 9.8),
             "sph": (0, 1, .0072, .0043), "pr": (0, 44.5, 1.7, 4.5), "pdsi": (-6.1, 7.9, 0, 2.7), "NDVI": (-9821, 9996, 5158, 2467),
             "erc": (0, 106, 37, 21), "population": (0, 2534, 26, 155)}
    code = {"np": np, "STATS": stats}
    for name in ("layer", "prepare"):
        exec("def " + name + source.split("def " + name)[1].split("\n\n")[0], code)

    rng, box = np.random.default_rng(2), np.s_[30:94, 40:104]
    draw = lambda low, high: rng.uniform(low, high, (64, 64)).astype("float32")
    before, after = ({"vs": draw(0, 12), "th": draw(0, 360), "tmmn": draw(270, 300), "tmmx": draw(280, 320), "sph": draw(0, .02), "pr": draw(0, 50)}
                     for _ in range(2))
    burning = (rng.random((64, 64)) < .02).astype("float32")
    empty = np.full((64, 64), np.nan)
    layers = {**before, "elevation": static["elevation"][box], "population": static["population"][box], "NDVI": static["NDVI_8"][box],
              "pdsi": empty, "erc": empty, "PrevFireMask": burning, "FireMask": burning, "landcover": static["landcover"][box],
              "burned_before": np.zeros((64, 64)), **{f"tomorrow_{k}": after[k] for k in ("vs", "th", "tmmx", "sph")}}
    expected, _ = code["prepare"]({"layers": np.array(list(layers)), "x": np.stack(list(layers.values()), -1)[None].astype("float32")})
    x = predict.model_input(static, (30, 40), burning, before, after, 8, {"stats": stats, "channels": 25})
    assert x.shape == (1, 64, 64, 25) and np.allclose(x, expected, atol=1e-4)


def test_score(static):
    """One finished day, one day that ended an hour ago, one from before the satellite file."""
    now = datetime.now(timezone.utc)
    done, running, old = (str((now - timedelta(days=d)).date()) for d in (3, 0, 30))
    values = np.zeros(4096, "uint8")
    values[[0, 1]] = 200
    fire = {"corner": [10, 20], "days": [{"score": base64.b64encode(values.tobytes()).decode(), "today": [0]}]}
    first = str((now - timedelta(days=7)).date())
    satellite.download = lambda url: HEADER + f"0,0,{first},9\n{at(static, 10, 21)},{done},50\n{at(static, 11, 20)},{done},50\n"
    with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()) as printed:
        logs = {}
        for target in (done, running, old):
            path = Path(d) / f"{target}.json"
            logs[path] = {"target": target, "fires": [fire]}
        score.add_what_burned(logs, static)
        assert [("burned" in log) for log in logs.values()] == [True, False, False] and "too old" in printed.getvalue()
        table = score.pixels_of(json.loads((Path(d) / f"{done}.json").read_text()))
    assert len(table) == 4096
    precision, recall, f1 = score.measures(table[:, 0] > 127, table[:, 2] == 1)
    assert precision == recall == .5 and abs(f1 - .5) < 1e-9
    assert score.measures(table[:, 1] == 1, table[:, 2] == 1)[0] == 0


if __name__ == "__main__":
    static = small_map()
    test_day()
    test_download()      # first: the tests below replace download()
    test_fire_pixels(static)
    test_tiles()
    test_weather()
    test_same_input_as_training(static)
    test_score(static)
    print("ok")
