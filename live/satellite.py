"""Reads the static maps and the fires seen by the MODIS satellites (NASA FIRMS). Used by predict.py and score.py."""
import csv
import io
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIRMS = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_{}.csv"


def download(url, waits=(5, 20)):
    """Tries three times: one lost connection must not cost the prediction of a day."""
    for wait in (*waits, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                return answer.read().decode()
        except OSError:          # also covers URLError and timeouts
            if wait is None:
                raise
            time.sleep(wait)


def load_static():
    return {k: v if v.ndim else float(v) for k, v in np.load(ROOT / "data/turkiye_static.npz").items()}


def observed_day(now):
    """The last day whose fires are known. Its next day is the one to predict, as in training.

    The MODIS satellites pass over Türkiye around 08:00 and 11:00 UTC and again at night, and the data comes
    about 3 hours later. GitHub often starts the evening run some hours late, even after midnight: that run
    still belongs to the day before.
    """
    return (now - timedelta(hours=15)).date()


def fire_pixels(static, period, min_confidence=0):
    """Row and column of every burning pixel, one list per day (UTC). period is "24h", "48h" or "7d"."""
    height, width = static["elevation"].shape
    days = {}
    for f in csv.DictReader(io.StringIO(download(FIRMS.format(period)))):
        r = int(np.floor((static["north"] - float(f["latitude"])) / static["step"]))
        c = int(np.floor((float(f["longitude"]) - static["west"]) / static["step"]))
        pixels = days.setdefault(f["acq_date"], set())      # also without a fire here: the satellite worked on this day
        if 0 <= r < height and 0 <= c < width and float(f["confidence"]) >= min_confidence:
            pixels.add((r, c))
    return {day: np.array(sorted(pixels), int).reshape(-1, 2) for day, pixels in days.items()}
