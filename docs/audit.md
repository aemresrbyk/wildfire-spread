# Technical audit, 29 December 2026

**Purpose and users.** A research and learning project: does a next-day fire model from the United States work in Türkiye? Readers are people who judge the method. It is not a warning service.

**Strengths.** Every score is compared with "same as today". Whole years are held out. The year 2025 was scored once. Gains have bootstrap ranges, and results that did not hold are reported.

**Compared with others.** [EFFIS](https://forest-fire.emergency.copernicus.eu) and [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) show danger and active fires, with far better coverage. They do not publish a next-day map from a learned model together with how often it was right, which is what this project adds.

## Found and fixed

| Severity | Finding | Fix |
|---|---|---|
| High | The daily run of 29 December failed: TensorFlow was pinned, NumPy was not, and NumPy 2.6 breaks it | `live/requirements.txt` with all three versions |
| High | The run is planned for 18:40 UTC but started between 22:22 and 02:03. After midnight, the script took the fires of one day, called them the next day, and predicted two days ahead | The day is the last one the satellites completed, as in training |
| High | When a prediction had expired, or the check had not run for days, the map still said "No wildfire was seen" | Only a fresh check without a fire may say so; "too old" and "did not work" have their own texts |
| Medium | A satellite file without the needed day looked like "no fire"; missing weather hours became average weather | Both stop the run with an error |
| Medium | One lost connection lost the prediction of the day | Three tries |
| Medium | A day could be scored before its last night pass had arrived | Six hours more |
| Low | The map library came from a CDN without a checksum | Checksums added |
| Medium | No tests | `tests/test_live.py`, also checks that the live input equals the preprocessing in notebook 05 |

## Open

- Live predictions have never been scored on a real fire. That needs a fire season.
- The scores in the README come from the saved outputs of the notebooks. Training was not repeated for this audit.
- 2025 has 21 samples from 16 fires: too few to say whether fine-tuning helps. More years are the only cure.
- MODIS is near the end of its life. VIIRS sees smaller fires, but the model would have to be trained on it.
