# Background: why and how

## Why this project

Every summer, large wildfires burn along the Aegean and Mediterranean coasts of Türkiye, in provinces such as İzmir, Muğla and Antalya. Knowing where a fire is likely to be tomorrow helps decide where to send crews and whom to warn first.

Physical fire-spread simulators exist, but they need detailed fuel maps and careful setup for each fire. A learned model works the other way: it looks at thousands of past fires seen from satellites and learns, from today's fire, weather and terrain, which pixels tend to burn the next day. It is fast and needs only data that is available everywhere.

The question this project asks is: **does a model trained on fires in the United States work in Türkiye?** Public training data of this kind exists for the United States. If a US model transfers, or can be adapted with a small number of Turkish fires, the same approach becomes usable where far less labelled data exists.

## Why these choices

**The dataset.** [Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447) is public, well documented and has a published baseline and neural network to compare against. Being able to reproduce the paper's baseline was the first check that the data was being read correctly.

**A U-Net.** The task is image in, image out: one answer for every pixel. A U-Net does exactly that and works well with small datasets. A small one (under half a million parameters) trains in minutes on a free GPU.

**No accuracy.** About 1% of pixels are fire. Precision, recall, F1 and AUC-PR measure how well the model finds the rare fire pixels instead.

**Strict use of the data splits.** Every decision, including the threshold, the training setting and whether to use test-time flips, was made on validation data. The test set was used once, at the end of each notebook. Choosing anything on test data would make the results look better than they are.

**One change at a time.** Each improvement was added on its own and trained from two random starts. A single run depends a lot on luck, and adding several changes at once would hide which one helped.

## How it was done

### Step 1: understand the data (notebook 01)

We looked at every layer of a few fires and counted the classes. Fire is 1.07% of training target pixels, and 2.35% are unknown.

Then we measured the simplest possible prediction, "whatever burns today burns tomorrow". On the test set it reached 35.7% precision and 27.3% recall, exactly the values in the paper. This confirmed that the data was read correctly.

### Step 2: train a U-Net (notebook 02)

The 12 layers were scaled, the wind was turned into a vector, and a small U-Net was trained with a loss that weighs fire pixels 3 times more.

The validation score peaked at epoch 7, after which the model started to memorise the training data. On the test set this U-Net clearly beat the baseline (AUC-PR 0.266 against 0.115), mainly by finding many more of the pixels that burned: 52.2% recall against 27.3%, at a lower precision (25.7% against 35.7%).

### Step 3: try to improve it (notebook 03)

Four ideas were tested one after another, each on top of the previous one: flipping and rotating the maps (with the wind flipped too), calmer training, a layer marking unknown pixels, and Dice loss.

All five settings scored between 0.2199 and 0.2225 on validation data. The notebook picked the highest, the setting with all four changes (0.2225), but the margin over the original setting (0.2221) is tiny. An earlier run of the same notebook ranked the settings differently, with the original setting first, so none of the four changes makes a reliable difference.

What did help, in both runs, was training 3 models with the chosen setting and averaging their scores: validation AUC-PR rose to 0.2258. Averaging over flipped maps at prediction time did not add anything (0.2255), so it was left out.

On the test set the 3-model average reached AUC-PR 0.288 (precision 28.4%, recall 50.6%), against 0.278 for a single model with the original setting from the same run. A bootstrap over the test samples put the gain between 0.005 and 0.0155. The gain is small but consistent.

### Step 4: collect fires in Türkiye (notebook 04)

The weather, drought and `erc` layers of the US data do not exist for Türkiye, so global products replaced them. To separate "the weather data is different" from "Türkiye is different", California fires the model had never seen were built with both sources.

The first search in Türkiye found few fires that lasted more than a day. Spain, Portugal, Italy and Greece were added because their climate and vegetation are closer to Türkiye than most of the US.

### Step 5: test and fine-tune (notebook 05)

The change of source cost almost nothing (0.363 to 0.360 in California). In Türkiye the unchanged model scored 0.201 against 0.091 for the baseline.

Five kinds of training were compared on held-out years. The best, fine-tuning on all Mediterranean fires with extra layers, reached 0.221. On the fires of 2025, used only once, it scored 0.197 against 0.194 for the unchanged model: no measurable gain. Its F1 was higher (0.292 against 0.248).

The idea for the extra layers came from the public description of the fire-risk system of OGM, the Turkish forest service. They made no clear difference here (0.221 with, 0.217 without).

### Step 6: map and live prediction

A small web page shows past fires, the predictions and what really burned. A script makes the same kind of prediction for fires burning now.

## What was learned

- The U-Net finds about half of the pixels that burn the next day. A bit more than one in four of its "will burn" pixels actually burns.
- The model overfits quickly. Common remedies (augmentation, regularisation, other losses) did not help on this data, so more tuning on the same data is unlikely to pay off much.
- Results move with training luck. The single U-Net scored 0.266 on the test set in notebook 02 and 0.278 in notebook 03, and running notebook 03 twice changed which setting came first. Differences smaller than about 0.005 in AUC-PR should not be trusted.
- 16-bit maths and compiled training steps made training about 3.5 times faster, which made the comparison in step 3 possible on a free GPU.
- A US model carries over to Türkiye in part: it ranks pixels about twice as well as the baseline, but a yes/no map from it is hardly better than "same as today".
- A gain on held-out years can vanish on a new year. Keeping 2025 aside showed that.

## What could come next

1. **More fires.** The Turkish test set is too small to measure small gains. Each summer adds a few more.
2. **Finer fire maps.** VIIRS sees fires at 375 m and would catch smaller fires than MODIS, but the model would have to be trained again.
3. **A real test of the live script** during a fire season, with the predictions stored and scored the next day.

## Limits

This is a research and learning project. Its precision is low, the Turkish test set is small, and it must not be used to make decisions during a real fire.
