# Wildfire Spread

Predicting where a wildfire will burn tomorrow from today's fire map, weather and terrain, using satellite data and a small U-Net.

The project is software only and trains on a free Google Colab GPU.

![Predictions on test fires](images/predictions.png)

*Five test fires. From left to right: today's fire, the score of a single U-Net, the score of the final model (average of 3 U-Nets), and what really burned the next day. Brighter means more likely to burn.*

## Status

- [x] Explore the data and reproduce the paper's persistence baseline
- [x] Train a U-Net that beats the baseline
- [x] Test improvements one at a time
- [ ] Collect past fires in Türkiye (İzmir, Muğla, Antalya) with Google Earth Engine
- [ ] Test the US-trained model on them, then fine-tune it
- [ ] Map demo

The question behind the next steps: **does a model trained on fires in the United States work in Türkiye?**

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

### What helped and what did not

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

## Notebooks

Run them in order. Each one downloads the data itself, so they also work on their own. The saved notebooks include the outputs and plots of the runs behind the results above.

| Notebook | What it does | GPU |
|---|---|---|
| [`01_explore_data.ipynb`](notebooks/01_explore_data.ipynb) | Looks at the layers, counts how rare fire is, measures the baseline | No |
| [`02_train_unet.ipynb`](notebooks/02_train_unet.ipynb) | Trains and evaluates one U-Net (about 8 minutes on a T4) | Yes |
| [`03_improve_model.ipynb`](notebooks/03_improve_model.ipynb) | Compares improvements, builds the final model (about 30 minutes on a T4) | Yes |

To run one: open [Google Colab](https://colab.research.google.com), choose **File → Upload notebook**, pick the file, choose a GPU under **Runtime → Change runtime type** for notebooks 2 and 3, then **Runtime → Run all**. Everything needed is already installed in Colab. To run locally, use `pip install -r requirements.txt`.

Notebook 3 saves the final model as `wildfire_models.zip`. Colab deletes it when the session ends, so download it and unzip it into a `models/` folder here. Git ignores that folder. [docs/usage.md](docs/usage.md) shows how to load it.

## Repository layout

```
notebooks/   the three notebooks, with their outputs
docs/        architecture, usage and background
images/      figures used in this README
models/      trained models (not in git, created by notebook 3)
```

## Data

[Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread): 18,545 samples from the United States, 2012-2020. Each sample is a 64 × 64 map at 1 km resolution with 12 input layers and tomorrow's fire as the target. The notebooks download it (about 2 GB); it is not stored here.

> F. Huot, R. L. Hu, N. Goyal, T. Sankar, M. Ihme, Y.-F. Chen. *Next Day Wildfire Spread: A Machine Learning Data Set to Predict Wildfire Spreading from Remote-Sensing Data.* [arXiv:2112.02447](https://arxiv.org/abs/2112.02447)

## Limits

This is a research and learning project. The model has only been tested on US fires, and its precision is low. Do not use it to make decisions during a real fire.

## License

[MIT](LICENSE)
