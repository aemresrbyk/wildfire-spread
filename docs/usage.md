# Usage

## Run the notebooks on Google Colab

This is the intended way. Colab already has every package installed, and its free T4 GPU is enough.

1. Open [Google Colab](https://colab.research.google.com) and choose **File → Upload notebook**.
2. For notebooks 02 and 03, choose **Runtime → Change runtime type → GPU**. Notebook 01 does not need one.
3. Choose **Runtime → Run all**.

| Notebook | Time on a T4 | Output |
|---|---|---|
| `01_explore_data.ipynb` | A few minutes (mostly the 2 GB download and one pass over the data) | Plots, class counts, baseline score |
| `02_train_unet.ipynb` | About 8 minutes | One U-Net, test scores, `wildfire_unet.keras` |
| `03_improve_model.ipynb` | About 30 minutes | Comparison table, final ensemble, test scores, `wildfire_models.zip` |

Each notebook downloads the dataset itself with `kagglehub`, so they can be run on their own and in any order.

Colab deletes its files when the session ends. Download `wildfire_models.zip` from the folder icon on the left as soon as notebook 03 finishes, and unzip it into a `models/` folder in this repository. Git ignores that folder.

If Colab refuses a GPU session with "Too many sessions", end the old one under **Runtime → Manage sessions**, after downloading anything you need from it.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

TensorFlow supports only some Python versions, so use one that TensorFlow lists as supported. Without a GPU, notebooks 02 and 03 run much more slowly.

## Use the saved models

This loads the final ensemble from `wildfire_models.zip` and predicts tomorrow's fire for the test samples. The preprocessing is the same as in notebook 03, and it reads the scaling statistics and channel count from `config.json`, so the input matches what the models were trained on.

```python
import json
import zipfile
from pathlib import Path

import kagglehub
import numpy as np
import tensorflow as tf

zipfile.ZipFile("wildfire_models.zip").extractall("models")
config = json.load(open("models/config.json"))
models = [tf.keras.models.load_model(f"models/model_{i}.keras", compile=False) for i in (1, 2, 3)]
assert not config["tta"], "this example does not apply test-time flips; see predict() in notebook 03"

SIZE = 64
STATS = config["stats"]
CHANNELS = config["channels"]
schema = {name: tf.io.FixedLenFeature([SIZE, SIZE], tf.float32)
          for name in [*STATS, "th", "PrevFireMask", "FireMask"]}

def prepare(record):
    s = tf.io.parse_single_example(record, schema)
    layers = [(tf.clip_by_value(s[name], low, high) - mean) / std
              for name, (low, high, mean, std) in STATS.items()]
    angle = s["th"] * np.pi / 180
    speed = tf.clip_by_value(s["vs"], 0., 10.) / 5
    layers += [-tf.sin(angle) * speed, -tf.cos(angle) * speed]
    layers += [tf.cast(s["PrevFireMask"] == 1, tf.float32), tf.cast(s["PrevFireMask"] < 0, tf.float32)]
    x = tf.stack(layers, -1)
    x = tf.where(tf.math.is_finite(x), x, 0.)
    return x[..., :CHANNELS], s["FireMask"]

data_dir = kagglehub.dataset_download("fantineh/next-day-wildfire-spread")
test_files = sorted(str(p) for p in Path(data_dir).rglob("*test*.tfrecord*"))

for x, y in tf.data.TFRecordDataset(test_files).map(prepare).batch(128).take(1):
    score = np.mean([tf.sigmoid(m(x, training=False)[..., 0]).numpy() for m in models], axis=0)
    fire_tomorrow = score > config["threshold"]
    print(score.shape, fire_tomorrow.sum(), "pixels predicted to burn")
```

- `score` holds a fire score between 0 and 1 for every pixel. `fire_tomorrow` is the yes/no answer at the threshold chosen on validation data.
- In `y`, `-1` marks pixels whose real outcome is unknown. Leave them out when you score the predictions.

## Use the models on other data

Data from another source or region must match the training data exactly:

- The same 1 km resolution and 64 × 64 tiles.
- The same layers, in the order given by `input_order`.
- The same units, scaled with the saved `stats`, **not** with statistics computed from the new data.
- `th` must be the direction the wind comes **from**, in degrees clockwise from north. `prepare` converts it to the direction it blows towards.

If any layer comes from a different product, expect the scores to change even when the fires are similar. [architecture.md](architecture.md) describes every step of the preprocessing.
