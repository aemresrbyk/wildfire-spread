"""Turns the held-out predictions of notebook 05 into demo/data.js, the data of the map."""
import base64
import json
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STEP = 1000 / 111319.49        # size of a pixel in degrees, as in notebook 04
N_FIRES = 14

# District centres, used only to give the fires a readable name
PLACES = {
    "Manavgat": (36.79, 31.44), "Gündoğmuş": (36.81, 32.00), "Alanya": (36.54, 32.00), "Gazipaşa": (36.27, 32.31),
    "Marmaris": (36.85, 28.27), "Köyceğiz": (36.97, 28.69), "Milas": (37.32, 27.78), "Bodrum": (37.03, 27.43),
    "Kavaklıdere": (37.44, 28.37), "Yatağan": (37.34, 28.14), "Menteşe": (37.22, 28.36), "Datça": (36.73, 27.69),
    "Fethiye": (36.65, 29.13), "Seydikemer": (36.65, 29.35), "Aydıncık": (36.14, 33.32), "Silifke": (36.38, 33.93),
    "Gülnar": (36.34, 33.40), "Anamur": (36.08, 32.84), "Kumluca": (36.37, 30.29), "Kaş": (36.20, 29.64),
    "Kemer": (36.60, 30.56), "Antalya": (36.90, 30.70), "Serik": (36.92, 31.10), "Karabağlar": (38.37, 27.12),
    "Seferihisar": (38.20, 26.84), "Menderes": (38.25, 27.13), "Çeşme": (38.32, 26.30), "Urla": (38.32, 26.76),
    "Foça": (38.67, 26.75), "Bergama": (39.12, 27.18), "Ödemiş": (38.23, 27.97), "Selçuk": (37.95, 27.37),
    "Kuşadası": (37.86, 27.26), "Söke": (37.75, 27.41), "Çine": (37.61, 28.06), "Bozdoğan": (37.67, 28.31),
    "Karacasu": (37.73, 28.60), "Buldan": (38.05, 28.83), "Manisa": (38.61, 27.43), "Akhisar": (38.92, 27.84),
    "Gördes": (38.93, 28.29), "Çanakkale": (40.15, 26.41), "Eceabat": (40.18, 26.36), "Ezine": (39.79, 26.34),
    "Ayvacık": (39.60, 26.40), "Balıkesir": (39.65, 27.88), "Bilecik": (40.15, 29.98), "Bursa": (40.19, 29.06),
    "Eskişehir": (39.77, 30.52), "Seyitgazi": (39.45, 30.70), "Afyonkarahisar": (38.76, 30.54), "Uşak": (38.68, 29.41),
    "Belen": (36.49, 36.19), "İskenderun": (36.59, 36.17), "Antakya": (36.20, 36.16), "Samandağ": (36.08, 35.98),
    "Kozan": (37.45, 35.81), "Karaisalı": (37.26, 35.06), "Osmaniye": (37.07, 36.25), "Kadirli": (37.37, 36.10),
    "Mersin": (36.80, 34.63), "Tarsus": (36.92, 34.89), "Isparta": (37.76, 30.55), "Sütçüler": (37.49, 30.98),
    "Burdur": (37.72, 30.29), "Bucak": (37.46, 30.59), "Denizli": (37.78, 29.09), "Acıpayam": (37.42, 29.35),
}


def nearest_place(lat, lon):
    return min(PLACES, key=lambda p: (PLACES[p][0] - lat) ** 2 + ((PLACES[p][1] - lon) * 0.8) ** 2)


def main():
    d = np.load(ROOT / "data/turkiye.npz")
    held = np.load(ROOT / "data/held_out_predictions.npz")
    layers = list(d["layers"])
    today = d["x"][..., layers.index("PrevFireMask")] == 1
    tomorrow = d["x"][..., layers.index("FireMask")]

    score = np.zeros(today.shape, "float32")
    score[held["index"]], score[held["index_2025"]] = held["tuned"], held["tuned_2025"]
    # Stretch the scores so that 0.5 is the decision threshold: easier to read on a map
    t = float(held["threshold"])
    shown = np.where(score < t, score / t * 0.5, 0.5 + (score - t) / (1 - t) * 0.5)

    size = {e: sum((tomorrow[i] == 1).sum() for i in np.where(d["event"] == e)[0]) for e in np.unique(d["event"])}
    fires = []
    for e in sorted(size, key=lambda e: -size[e])[:N_FIRES]:
        days, lats, lons = [], [], []
        for i in sorted(np.where(d["event"] == e)[0], key=lambda i: d["day"][i]):
            north, west = float(d["north"][i]), float(d["west"][i])
            rows, cols = np.where(today[i])
            lats += list(north - (rows + 0.5) * STEP)
            lons += list(west + (cols + 0.5) * STEP)
            days.append({
                "target": date.fromordinal(int(d["day"][i])).isoformat(),
                "bounds": [[north - 64 * STEP, west], [north, west + 64 * STEP]],
                "today": np.flatnonzero(today[i]).tolist(),
                "burned": np.flatnonzero(tomorrow[i] == 1).tolist(),
                "unknown": np.flatnonzero(tomorrow[i] < 0).tolist(),
                "score": base64.b64encode(np.round(shown[i] * 255).astype("uint8").tobytes()).decode(),
            })
        name = nearest_place(np.median(lats), np.median(lons))
        fires.append({"name": f"{name}, {days[0]['target'][:4]}", "days": days})
    fires.sort(key=lambda f: f["days"][0]["target"], reverse=True)
    text = "window.FIRES = " + json.dumps(fires, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (ROOT / "demo/data.js").write_text(text, encoding="utf-8")
    print(f"{len(fires)} fires, {sum(len(f['days']) for f in fires)} days, {len(text) / 1e6:.1f} MB")
    print([f["name"] for f in fires])


if __name__ == "__main__":
    main()
