# Architecture

How the data flows from the satellite records to a fire prediction, and why each part is built the way it is.

```mermaid
flowchart LR
    A[TFRecord files<br>12 input layers + target] --> B[Preprocessing<br>clip, scale, wind vector]
    B --> C[13 or 14 channels<br>64 x 64]
    C --> D[U-Net]
    D --> E[Logit per pixel]
    E --> F[Sigmoid<br>fire score 0-1]
    F --> G[Average of 3 models]
    G --> H[Threshold<br>chosen on validation]
    H --> I[Tomorrow's fire map]
```

## 1. Input data

Each sample of the [Next Day Wildfire Spread](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) dataset is a 64 × 64 tile at about 1 km per pixel. The files are split into training (14,979 samples), validation (1,877) and test (1,689).

| Raw layer | Meaning | Unit |
|---|---|---|
| `elevation` | Terrain height | m |
| `th` | Wind direction, where the wind comes **from**, clockwise from north | degrees |
| `vs` | Wind speed | m/s |
| `tmmn`, `tmmx` | Daily minimum and maximum temperature | K |
| `sph` | Specific humidity | kg/kg |
| `pr` | Precipitation | mm |
| `pdsi` | Palmer drought severity index (negative is dry) | - |
| `NDVI` | Vegetation index | scaled |
| `erc` | Energy release component | - |
| `population` | Population density | people/km² |
| `PrevFireMask` | Fire today: `1` fire, `0` no fire, `-1` unknown | - |
| `FireMask` | Fire tomorrow, same coding. **The target** | - |

Fire is rare: in the training targets, 1.07% of pixels are fire, 96.58% no fire and 2.35% unknown. A model that always answers "no fire" is 98.90% accurate on the known pixels, which is why accuracy is never used.

## 2. Preprocessing

The `prepare` function in notebooks 02 and 03 turns one record into model channels.

**Scaling.** The layers have very different ranges: elevation runs into thousands, humidity is in thousandths. Each of the 10 continuous layers is clipped to a fixed range, then the mean is subtracted and the result divided by the standard deviation:

```
scaled = (clip(value, min, max) - mean) / std
```

The `(min, max, mean, std)` values are the statistics published with the dataset code. They are fixed numbers, not computed from our data, so any new data (for example from Türkiye) must be scaled with exactly the same values.

**Wind as a vector.** A direction in degrees is a poor input: 359° and 1° are almost the same direction but far apart as numbers. Direction and speed are combined into two components of the direction the wind blows **towards**:

```
angle      = th × π / 180
speed      = clip(vs, 0, 10) / 5
wind_east  = -sin(angle) × speed
wind_north = -cos(angle) × speed
```

The minus signs turn "comes from" into "blows towards", so a positive `wind_east` means the wind pushes the fire east.

**Fire and unknown pixels.** Today's fire becomes a 0/1 layer. Notebook 03 can add a second 0/1 layer that marks pixels of today's map that are unknown (for example under cloud). Any value that is not a finite number is set to 0.

**Model channels**, in this exact order:

| Index | Channel | Index | Channel |
|---|---|---|---|
| 0 | `elevation` | 7 | `NDVI` |
| 1 | `vs` | 8 | `erc` |
| 2 | `tmmn` | 9 | `population` |
| 3 | `tmmx` | 10 | `wind_east` |
| 4 | `sph` | 11 | `wind_north` |
| 5 | `pr` | 12 | `fire` (today) |
| 6 | `pdsi` | 13 | `unknown` (optional) |

Notebook 02 uses the first 13. The final model from notebook 03 uses all 14. The order is saved in `config.json` (see section 7).

**Target and weights.** The target is `1` where tomorrow's map shows fire and `0` elsewhere. Pixels where tomorrow is unknown (`-1`) get a weight of 0, so the model neither learns from them nor is scored on them.

## 3. Model: a small U-Net

A U-Net is a convolutional network that takes an image and returns an image of the same size, which matches the task: one fire score for every pixel.

| Stage | Output size | What it does |
|---|---|---|
| Input | 64 × 64 × 13 or 14 | The model channels |
| Down block 1 | 64 × 64 × 32 | Two 3×3 convolutions, each with batch normalization and ReLU |
| Max pooling + down block 2 | 32 × 32 × 64 | Halves the map, looks at a wider area |
| Max pooling + middle block + dropout 0.3 | 16 × 16 × 128 | Widest view: each value summarises a large area |
| Upsampling + concat with block 2 + up block 2 | 32 × 32 × 64 | Grows the map back, brings back detail |
| Upsampling + concat with block 1 + up block 1 | 64 × 64 × 32 | Full size again |
| 1×1 convolution | 64 × 64 × 1 | One logit per pixel |

The down path answers "what is around here?", the up path answers "where exactly?". The skip connections (`concatenate`) carry fine detail from the down path straight across to the up path, since pooling throws it away.

With 13 input channels the model has 476,353 parameters (288 more with 14, all in the first convolution). It is kept small on purpose: there are only about 15,000 training samples, and a larger model would memorise them faster.

The output is a *logit*. The sigmoid function turns it into a score between 0 and 1.

## 4. Loss

**Weighted cross-entropy.** Because fire pixels are rare, missing a fire pixel costs 3 times more than a false alarm (`pos_weight = 3`). Without this the model drifts towards "no fire everywhere". Unknown target pixels are multiplied by 0.

**Dice loss** (optional, notebook 03). Measures how well the predicted fire area overlaps the real one, as a whole rather than pixel by pixel. When used, it is added with a weight of 0.1. The final model uses it, but its effect on the score is within the noise between runs (see section 6).

## 5. Training

**Notebook 02** uses the standard Keras `fit` loop:

- Adam optimiser, learning rate 0.001, batch size 64, up to 40 epochs.
- Validation AUC-PR is measured after every epoch.
- The learning rate is multiplied by 0.3 if the score does not improve for 3 epochs.
- Training stops if the score does not improve for 6 epochs, and the best weights are restored.

In the recorded run the validation score peaked at epoch 7 (0.2200) and training stopped after epoch 13. After that point the training score kept rising while the validation score fell: the model was memorising.

**Notebook 03** uses its own loop so it can test several options quickly:

- All data is loaded into memory as 16-bit numbers.
- Mixed precision (most maths in 16 bits) with loss scaling, which stops very small gradients from becoming zero.
- The training step is compiled with XLA (`jit_compile=True`).

Together these made training about 3.5 times faster than a first version without them.

- Up to 20 epochs. The weights from the epoch with the best validation AUC-PR are kept.
- The options tested:
  - **Augmentation:** random flips and transposes. The wind components are flipped with the map, otherwise the model would learn that wind pushes fire the wrong way. A small test in the notebook checks all 8 orientations.
  - **Calmer training:** AdamW with weight decay, a cosine learning-rate schedule and an exponential moving average (EMA) of the weights.
  - **Unknown layer:** channel 13.
  - **Dice loss.**

## 6. Final model and evaluation

**Choosing the setting.** Each setting is trained from 2 random starts, and the one with the best mean validation AUC-PR is chosen. In the recorded run this was the last row, with all four options (0.2225). All five settings scored between 0.2199 and 0.2225, and an earlier run of the same notebook put the original setting first (0.2253) and the full setting second (0.2224). With differences this small, the choice is close to a coin toss, and the options should be read as making no reliable difference.

**Ensemble.** One more model is trained with the chosen setting (seeds 1, 2 and 3), and the 3 models' scores are averaged. Different models make mistakes in different places, so the average is steadier.

**Test-time augmentation (TTA).** Averaging over the 8 flipped versions of each map was tested on validation data. It lowered the score, so it is switched off (`"tta": false`).

**Threshold.** The score is turned into "fire / no fire" with the threshold that gives the best F1 on validation data, searched from 0.05 to 0.925 in steps of 0.025. The test data is never used to choose anything.

**Metrics,** always computed only on pixels whose target is known:

- **Precision:** of the pixels predicted to burn, the share that really burned.
- **Recall:** of the pixels that really burned, the share that was predicted.
- **F1:** the harmonic mean of precision and recall.
- **AUC-PR:** area under the precision-recall curve. It sums up the trade-off over all thresholds, and is the main score used to compare models.

**Bootstrap.** To check that the gain over a single model is not luck in which fires ended up in the test set, the test samples are redrawn with replacement 500 times and the AUC-PR difference is recomputed each time. The 95% range of the difference was 0.005 to 0.0155, entirely above zero. This does not cover the luck of the random start during training.

## 7. Saved files

Notebook 03 writes `wildfire_models.zip`:

```
model_1.keras
model_2.keras
model_3.keras
config.json
```

`config.json` contains everything needed to use the models in the same way:

| Key | Meaning |
|---|---|
| `threshold` | Decision threshold chosen on validation data |
| `tta` | Whether to average over the 8 flips |
| `channels` | Number of input channels the models expect |
| `setting` | Name of the training setting that was chosen |
| `input_order` | Channel names in order |
| `stats` | `(min, max, mean, std)` for each scaled layer |

See [usage.md](usage.md) for code that loads and runs these models.

## 8. Data for Türkiye (notebook 04)

**Finding fires.** MOD14A1 fire pixels are grouped into events that are close in space and time. Pixels outside the country and places that burn in about a third of the years or more (factories, stubble) are removed. An event needs at least 5 detections on at least 2 days, mostly on natural vegetation.

**Sources.** GRIDMET covers only the United States, so weather comes from ERA5-Land and drought from TerraClimate (which had no data for 2025, so that layer is empty there). `erc` has no equivalent and is left empty, which is 0 after scaling. The California fires of 2021-2024 are built twice, once from each set of sources, to measure what this change costs.

| Set | Samples | Fires | Years |
|---|---|---|---|
| Türkiye | 133 | 76 | 2012-2025 |
| Spain and Portugal | 714 | 408 | 2012-2024 |
| Italy | 230 | 159 | 2012-2024 |
| Greece | 165 | 82 | 2012-2024 |
| California (two versions) | 400 | 134 | 2021-2024 |

**Extra layers.** Vegetation type, burns of the previous 5 years, and the weather of the target day. The last one is measured weather, so it acts as a perfect forecast.

## 9. Fine-tuning (notebook 05)

- Each of the 3 US models is trained for 8 more epochs with AdamW at a learning rate of 0.0001, with random flips. Batch normalization keeps the statistics learned on US data.
- Extra layers enter through new weights in the first convolution that start at 0, so the model starts exactly as good as before.
- ERA5-Land wind is multiplied by 2.01, the ratio to GRIDMET measured in California. This made no real difference to the scores.
- Years are held out in 4 groups (2012-2016, 2017-2020, 2021, 2022-2024), in all countries at once, because a Greek and a Turkish fire can share a tile. The threshold for a group is chosen on the other groups.
- Uncertainty comes from redrawing whole fires 1,000 times.

The final models and their `config.json` are saved in `models/turkiye/`. The file has one more key, `wind_ratio`, and its `input_order` lists 25 channels.
