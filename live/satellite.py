"""Reads the static maps and the fires seen by the MODIS satellites (NASA FIRMS). Used by predict.py and score.py."""
import csv
import io
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIRMS = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_{}.csv"


def download(url):
    with urllib.request.urlopen(url, timeout=60) as answer:
        return answer.read().decode()


def load_static():
    return {k: v if v.ndim else float(v) for k, v in np.load(ROOT / "data/turkiye_static.npz").items()}


def fire_pixels(static, period, min_confidence=0):
    """Row and column of every burning pixel. period is "24h", or "7d" for a dictionary with one list per day."""
    height, width = static["elevation"].shape
    days = {}
    for f in csv.DictReader(io.StringIO(download(FIRMS.format(period)))):
        r = int(np.floor((static["north"] - float(f["latitude"])) / static["step"]))
        c = int(np.floor((float(f["longitude"]) - static["west"]) / static["step"]))
        pixels = days.setdefault(f["acq_date"], set())
        if 0 <= r < height and 0 <= c < width and float(f["confidence"]) >= min_confidence:
            pixels.add((r, c))
    if period == "24h":
        days = {"all": set().union(*days.values())}
    days = {day: np.array(sorted(pixels), int).reshape(-1, 2) for day, pixels in days.items()}
    return days["all"] if period == "24h" else days
