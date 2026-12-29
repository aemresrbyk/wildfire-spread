# Wildfire Spread

**[Open the map of past fires](https://aemresrbyk.github.io/wildfire-spread/)**

Predicting where a wildfire will burn tomorrow from today's fire map, weather and terrain, using satellite data and a small U-Net.

The model is trained on fires in the United States and then tested and fine-tuned on fires in **Türkiye**. The project is software only and trains on a free Google Colab GPU.

![Predictions on test fires](images/predictions.png)

*Five test fires. From left to right: today's fire, the score of a single U-Net, the score of the final model (average of 3 U-Nets), and what really burned the next day. Brighter means more likely to burn.*

## Status

- [x] Explore the data and reproduce the paper's persistence baseline
- [x] Train a U-Net that beats the baseline
- [x] Test improvements one at a time
- [x] Collect past fires in Türkiye and other Mediterranean countries with Google Earth Engine
- [x] Test the US-trained model on them, then fine-tune it
- [x] Map demo, and a script that predicts for fires burning now

The question behind the project: **does a model trained on fires in the United States work in Türkiye?** Short answer: partly. It ranks the pixels at risk clearly better than "same as today", but less well than in the US, and fine-tuning has not brought a proven improvement.

## How it works

1. **Input.** For a 64 × 64 km area, the model gets 12 maps at 1 km per pixel: terrain, wind, temperature, humidity, rain, drought, vegetation, energy release, population and today's fire.
2. **Preprocessing.** Each layer is scaled to a similar range, and wind direction and speed are turned into an east and a north component, so that 359° and 1° are close to each other.
3. **Model.** A small U-Net (about 476,000 parameters) turns these maps into one fire score per pixel.
4. **Final answer.** The scores of 3 U-Nets are averaged and compared with a threshold chosen on validation data.

[docs/architecture.md](docs/architecture.md) explains every step and the reasons behind it.

## Results

Measured on the 1,689 test samples of the dataset, which were never used for training or for any choice.

| Method | Precision | Recall | F1 | AUC-PR |
|---|---|---|---|---|
| Same as today (persistence) | 35.7% | 27.3% | 0.309 | 0.115 |
| Single U-Net | 26.2% | 51.4% | 0.348 | 0.278 |
| **Final model: average of 3 U-Nets** | **28.4%** | **50.6%** | **0.364** | **0.288** |

- **Precision:** of the pixels predicted to burn, the share that really burned. **Recall:** of the pixels that really burned, the share that was predicted. **AUC-PR** sums up this trade-off over all thresholds and is the main score.
- The model finds about half of the pixels that burn the next day. A bit more than one in four of its "will burn" pixels really burns.
- At the same precision as the baseline (35.7%), the final model reaches 38.1% recall, against 27.3% for the baseline.
- The paper reports an AUC-PR of 0.284 for its neural network. The evaluation setups may not be identical, so treat this as an approximate comparison.
- A bootstrap over the test samples puts the AUC-PR gain of the final model over the single U-Net between 0.005 and 0.0155.

Accuracy is not reported: only about 1% of pixels are fire, so a model that always says "no fire" would already be 98.9% accurate.

### Türkiye

133 samples from 76 fires in western and southern Türkiye, 2012-2025. Whole years are held out in turn, so a model is never scored on a year it was trained on. The year 2025 was scored once, after every choice was made.

| Method | 2012-2024: F1 | 2012-2024: AUC-PR | 2025: F1 | 2025: AUC-PR |
|---|---|---|---|---|
| Same as today (persistence) | 0.291 | 0.091 | 0.275 | 0.083 |
| US model, unchanged | 0.296 | 0.201 | 0.248 | 0.194 |
| US model, fine-tuned on Mediterranean fires | 0.327 | 0.221 | 0.292 | 0.197 |

![Predictions on Turkish fires](images/turkiye_predictions.png)

*Five of the largest Turkish fires. Blue is water.*

- **The US model transfers in part.** Its AUC-PR is about twice the baseline, but at a fixed threshold its F1 is no better than the baseline.
- **Fine-tuning is not proven to help.** The gain in AUC-PR on 2012-2024 has a 95% range of +0.001 to +0.051, and the setting was the best of five. On 2025 the gain disappears (-0.034 to +0.032), but 21 samples from 16 fires cannot settle the question.
- **The weather source is not the problem.** On the same California fires of 2021-2024 the model scores 0.363 with the US weather data and 0.360 with the global data used for Türkiye.
- **The fires are real.** 58 of the 65 Turkish events since 2016 also appear in the burnt-area records of EFFIS, the European forest fire service.
- AUC-PR depends on how much of the area burns, so compare it only within a column, not with the US table above.

### What helped and what did not

These experiments use the US data.

Validation AUC-PR, mean of 2 random starts. Each row adds one change to the row before it.

| Setting | AUC-PR |
|---|---|
| Original | 0.2221 |
| + flipping and rotating the maps (wind included) | 0.2223 |
| + calmer training (AdamW, cosine schedule, EMA) | 0.2211 |
| + layer marking unknown pixels | 0.2199 |
| + Dice loss | 0.2225 |
| **+ Dice loss, average of 3 models** | **0.2258** |
| + Dice loss, average of 3 models + test-time flips | 0.2255 |

- All five settings lie within 0.003 of each other. An earlier run of the same notebook ranked them differently (the original setting came first there), so these single changes make no reliable difference.
- The notebook picks the setting with the highest score, which was the last one here. The final model therefore uses all four changes.
- Averaging 3 models was the only step that helped in both runs.

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Data, preprocessing, the U-Net, loss, training, evaluation, saved files, and why each is built that way |
| [Usage](docs/usage.md) | Running the notebooks on Colab or locally, loading the saved models, using them on other data |
| [Background](docs/background.md) | Why the project exists, why these choices, how each step was done, what was learned, what comes next |
| [Audit](docs/audit.md) | Faults found and fixed in December 2026, and what is still open |

## Notebooks

Run them in order. The first three download the data themselves, so they also work on their own. Notebook 5 needs the results of notebooks 3 and 4. The saved notebooks include the outputs and plots of the runs behind the results above.

| Notebook | What it does | GPU |
|---|---|---|
| [`01_explore_data.ipynb`](notebooks/01_explore_data.ipynb) | Looks at the layers, counts how rare fire is, measures the baseline | No |
| [`02_train_unet.ipynb`](notebooks/02_train_unet.ipynb) | Trains and evaluates one U-Net (about 8 minutes on a T4) | Yes |
| [`03_improve_model.ipynb`](notebooks/03_improve_model.ipynb) | Compares improvements, builds the final model (about 30 minutes on a T4) | Yes |
| [`04_collect_turkiye.ipynb`](notebooks/04_collect_turkiye.ipynb) | Finds past fires in Türkiye, Spain, Portugal, Italy, Greece and California and builds samples in the same format. Needs a free Earth Engine account | No |
| [`05_test_in_turkiye.ipynb`](notebooks/05_test_in_turkiye.ipynb) | Tests and fine-tunes the model on Turkish fires (about 1 hour 40 minutes on a laptop) | No |

To run one: open [Google Colab](https://colab.research.google.com), choose **File → Upload notebook**, pick the file, choose a GPU under **Runtime → Change runtime type** for notebooks 2 and 3, then **Runtime → Run all**. Everything needed is already installed in Colab. To run locally, use `pip install -r requirements.txt`.

Notebook 3 saves the final model as `wildfire_models.zip`. Colab deletes it when the session ends, so download it and unzip it into a `models/` folder here. Git ignores that folder. [docs/usage.md](docs/usage.md) shows how to load it.

## Map demo

The [map](https://aemresrbyk.github.io/wildfire-spread/) shows 14 past fires in Türkiye: today's fire, the prediction, and what really burned. It is available in Turkish and English. To see it on your own computer, run `python -m http.server 8000 --directory demo` and open http://localhost:8000.

`python live/predict.py` predicts for fires burning now, from open satellite and weather data. `python live/score.py` later compares these predictions with what really burned. GitHub runs both every day, adds new predictions to the map and keeps them on the [`live-log`](https://github.com/aemresrbyk/wildfire-spread/tree/live-log) branch. So far it was tried with an imaginary fire only, because nothing was burning in the area when it was written. [docs/usage.md](docs/usage.md) explains both.

## Repository layout

```
notebooks/   the five notebooks, with their outputs
demo/        map of past fires
live/        prediction for fires burning now
tests/       tests of the live scripts
docs/        architecture, usage and background
images/      figures used in this README
models/      trained models (not in git, created by notebooks 3 and 5)
data/        collected fires (not in git, created by notebook 4)
```

## Data

[Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread): 18,545 samples from the United States, 2012-2020. Each sample is a 64 × 64 map at 1 km resolution with 12 input layers and tomorrow's fire as the target. The notebooks download it (about 2 GB); it is not stored here.

> F. Huot, R. L. Hu, N. Goyal, T. Sankar, M. Ihme, Y.-F. Chen. *Next Day Wildfire Spread: A Machine Learning Data Set to Predict Wildfire Spreading from Remote-Sensing Data.* [arXiv:2112.02447](https://arxiv.org/abs/2112.02447)

Notebook 4 builds its samples from public Earth Engine datasets: MODIS (fire, land cover, burnt area), VIIRS (vegetation), SRTM, GPWv4, ERA5-Land, GRIDMET and TerraClimate. The live script uses NASA FIRMS and [Open-Meteo](https://open-meteo.com). The check of the fires uses [EFFIS](https://forest-fire.emergency.copernicus.eu).

## Limits

This is a research and learning project. The precision is low: in Türkiye about one in four or five pixels predicted to burn really burns. The Turkish test set is small, and almost half of its samples come from the summer of 2021. MODIS sees fires at 1 km, so small, short or cloud-covered fires are missing. Do not use it to make decisions during a real fire.

## License

[MIT](LICENSE)
