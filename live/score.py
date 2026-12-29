"""Compares the predictions saved by predict.py with the fires seen on the day they were made for.

    python live/score.py

Run it at least once every few days: the open satellite file goes back only 7 days. What burned is added to
the files in live/log/, so earlier results are kept.

Clouds hide fires and this file does not say where it was cloudy, so a low score can also mean a cloudy day.
"""
import base64
import json
from datetime import datetime, timedelta, timezone

import numpy as np
from satellite import ROOT, fire_pixels, load_static

SIZE = 64


def add_what_burned(logs, static):
    # Only finished days. 6 hours more, because the data of the last night pass comes later
    today = str((datetime.now(timezone.utc) - timedelta(hours=6)).date())
    waiting = [p for p, log in logs.items() if "burned" not in log and log["target"] < today]
    seen = fire_pixels(static, "7d") if waiting else {}
    for path in waiting:
        log = logs[path]
        # The oldest day in the file can be incomplete
        if log["target"] not in seen or log["target"] == min(seen):
            print(f"{log['target']}: too old, the satellite file no longer covers this day")
            continue
        log["burned"] = seen[log["target"]].tolist()
        path.write_text(json.dumps(log))


def pixels_of(log):
    """Score, burning today and burned tomorrow for every pixel. Pixels shared by two tiles count once."""
    burned, found = set(map(tuple, log["burned"])), {}
    for fire in log["fires"]:
        day, (r, c) = fire["days"][0], fire["corner"]
        score, today = np.frombuffer(base64.b64decode(day["score"]), "uint8"), set(day["today"])
        for i in range(SIZE * SIZE):
            place = (r + i // SIZE, c + i % SIZE)
            old = found.get(place, (0, False, False))
            found[place] = (max(old[0], int(score[i])), old[1] or i in today, place in burned)
    return np.array(list(found.values()))


def measures(predicted, burned):
    hits = np.sum(predicted & burned)
    precision, recall = hits / max(predicted.sum(), 1), hits / max(burned.sum(), 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)


def main():
    logs = {p: json.loads(p.read_text()) for p in sorted((ROOT / "live/log").glob("*.json"))}
    logs = {p: log for p, log in logs.items() if log["fires"]}    # days without a fire have nothing to score
    add_what_burned(logs, load_static())
    done = {log["target"]: pixels_of(log) for log in logs.values() if "burned" in log}
    if not done:
        print("Nothing to score yet.")
        return
    print(f"{'day':12s}{'burned':>8s}   {'model: precision, recall, F1':32s}same as today: precision, recall, F1")
    for name, table in [*done.items(), ("all days", np.concatenate(list(done.values())))]:
        burned = table[:, 2] == 1
        row = "{:9.1%}{:9.1%}{:7.3f}".format
        print(f"{name:12s}{burned.sum():8d}   {row(*measures(table[:, 0] > 127, burned)):32s}{row(*measures(table[:, 1] == 1, burned))}")


if __name__ == "__main__":
    main()
