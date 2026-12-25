"""Data loading, cleaning and the final model. Used by app.py."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# The exact version of the contest files used in this project
BASE = ("https://raw.githubusercontent.com/seg/2016-ml-contest/"
        "160430c84659785c7cfc74fd380ffa05c387b8cb/")

FACIES = {1: "Sandstone", 2: "Coarse siltstone", 3: "Fine siltstone",
          4: "Marine siltstone/shale", 5: "Mudstone", 6: "Wackestone",
          7: "Dolomite", 8: "Packstone-grainstone", 9: "Bafflestone"}
NEIGHBOURS = {1: [2], 2: [1, 3], 3: [2], 4: [5], 5: [4, 6], 6: [5, 7, 8],
              7: [6, 8], 8: [6, 7, 9], 9: [7, 8]}
LOGS = ["GR", "ILD_log10", "PHIND", "DeltaPHI", "PE"]
FEATURES = LOGS + ["NM_M", "RELPOS"]


def load_labelled_wells():
    """Nine cored wells, without the copied rows (Recruit F9) and repeated depths."""
    df = pd.read_csv(BASE + "facies_vectors.csv")
    df = df[df["Well Name"] != "Recruit F9"]
    repeated = df.duplicated(["Well Name", "Depth"], keep=False)
    wrong_flag = repeated & df["Formation"].str.endswith("SH") & (df["NM_M"] == 2)
    df = df[~wrong_flag].drop_duplicates(["Well Name", "Depth"])
    return df.rename(columns={"Facies": "core"}).reset_index(drop=True)


def load_blind_wells():
    """STUART and CRAWFORD. Core code 11 is not one of the nine facies, so it is left empty."""
    logs = pd.read_csv(BASE + "validation_data_nofacies.csv")
    core = pd.read_csv(BASE + "blind_stuart_crawford_core_facies.csv")
    core = core.rename(columns={"WellName": "Well Name", "Depth.ft": "Depth", "LithCode": "core"})
    core = core[core["core"] != 11]
    return logs.merge(core[["Well Name", "Depth", "core"]], on=["Well Name", "Depth"], how="left")


def train_model(wells, features=FEATURES):
    """The final model chosen in notebook 5. With features=LOGS it uses the five logs alone."""
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          SVC(C=1, gamma=0.03, class_weight="balanced"))
    return model.fit(wells[features], wells["core"])


def add_predictions(model, well):
    """Add the predicted facies, and the gap between the best and second-best facies score."""
    inputs = well[list(model.feature_names_in_)]
    ranked = np.sort(model.decision_function(inputs), axis=1)
    return well.assign(predicted=model.predict(inputs), gap=ranked[:, -1] - ranked[:, -2])


def predict_labelled_wells(wells, features=FEATURES):
    """Predict each labelled well with a model trained on the other eight."""
    parts = []
    for name in wells["Well Name"].unique():
        held_out = wells["Well Name"] == name
        parts.append(add_predictions(train_model(wells[~held_out], features), wells[held_out]))
    return pd.concat(parts)


def accuracy(table):
    """Exact and adjacent accuracy, for samples that have a core label."""
    known = table.dropna(subset=["core"])
    exact = (known["core"] == known["predicted"]).mean()
    near = np.mean([guess == truth or guess in NEIGHBOURS[truth]
                    for truth, guess in zip(known["core"], known["predicted"])])
    return len(known), exact, near
