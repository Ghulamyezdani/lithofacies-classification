# Lithofacies classification from well logs

Predicts the rock type (one of nine facies) at each half-foot of depth in a well, and tests the result on wells the model has never seen.

![Demo showing the CRAWFORD blind well](images/demo.png)

## Main result

A class-weighted SVM, trained on nine cored wells and scored once on two blind wells (800 samples):

| | Accuracy | Macro F1 |
| --- | --- | --- |
| **Final model, blind wells** | **0.51** | **0.46** |
| Final model, whole-well validation | 0.50 | 0.46 |
| Always the most common facies, blind wells | 0.14 | 0.03 |

For comparison, on the same two wells the [contest leaderboard](https://github.com/seg/2016-ml-contest#leaderboard) lists 0.427 for the original SVM and 0.641 for the winner. Those figures are accuracy.

## What I found

- **Random splits mislead.** Random Forest scored 0.69 with a random split but 0.52 on unseen wells, because samples half a foot apart are nearly identical.
- **The public dataset contains a leak.** The pseudo-well "Recruit F9" holds 80 copied rows. Of these, 74 come from the labelled wells and 6 from the blind well STUART. They are removed here.
- **Simple log interpretation is a strong baseline.** One gamma ray cutoff separates carbonate from siliciclastic rock with 82% accuracy on unseen wells. Models using the same logs reach about 88%.
- **Class weights matter more than the choice of model.** They raised macro F1 for all four model types.
- **Most errors are between similar rocks**, mainly mudstone against wackestone and fine against coarse siltstone.

## Notebooks

| Notebook | What it does |
| --- | --- |
| [01](notebooks/01_load_and_check_data.ipynb) | Loads and checks the data, finds the copied rows |
| [02](notebooks/02_explore_logs.ipynb) | Compares the logs with core facies |
| [03](notebooks/03_interpret_logs.ipynb) | Shale volume, porosity, lithology, cutoff rules and one well interpreted in full |
| [04](notebooks/04_compare_models.ipynb) | Compares four models with whole-well validation |
| [05](notebooks/05_tune_and_study_errors.ipynb) | Tunes the models, studies errors and fixes the blind-test rules |
| [06](notebooks/06_blind_test.ipynb) | Scores the two blind wells once |

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

The notebooks also need `xgboost` and `jupyter`, or open them in Google Colab. An internet connection is needed, because the data is downloaded when the code runs.

In the demo, each labelled well is predicted by a model trained on the other eight, so the scores shown are for unseen wells.

## Limits

- The model learned from one geological setting in Kansas. It should not be used on another field without new labelled wells.
- It needs `NM_M` and `RELPOS`, which come from a geologist's interpretation of the layers.
- PE is missing in two wells and is filled with the median of the training wells.
- Two blind wells are a small test: accuracy was 0.58 in one and 0.45 in the other.
- Water saturation is not calculated, because the data has no formation water resistivity.

## Data

[SEG 2016 machine learning contest](https://github.com/seg/2016-ml-contest), from the Hugoton and Panoma gas fields. The dataset is not openly licensed, so it is downloaded from the source and not included here.
