"""Streamlit demo: predicted rock types beside the well logs."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from facies import (FACIES, FEATURES, LOGS, accuracy, add_predictions, load_blind_wells,
                    load_labelled_wells, predict_labelled_wells, train_model)

ORANGE, BLUE = "#eb6834", "#2a78d6"
UPLOAD = "Upload my own well"

st.set_page_config(page_title="Lithofacies from well logs", layout="wide")


@st.cache_resource(show_spinner="Downloading the data and training the model...")
def prepare():
    labelled = load_labelled_wells()
    model = train_model(labelled)
    held_out = predict_labelled_wells(labelled)
    blind = add_predictions(model, load_blind_wells())
    # The least clear quarter of held-out samples was right much less often (notebook 5)
    unsure_below = held_out["gap"].quantile(0.25)
    return labelled, model, held_out, blind, unsure_below


def break_gaps(well):
    """Insert an empty row where samples are missing, so lines do not cross gaps."""
    starts = well.loc[well["Depth"].diff().shift(-1) > 0.5, "Depth"]
    return pd.concat([well, pd.DataFrame({"Depth": starts + 0.25})]).sort_values("Depth")


def plot_well(well):
    has_core = well["core"].notna().any()
    fig, axes = plt.subplots(1, 7 if has_core else 6, figsize=(14, 9), sharey=True)
    lines = break_gaps(well)
    labels = ["GR (API)", "Resistivity (ohm-m)", "PHIND (%)", "DeltaPHI (%)", "PE (b/e)"]
    for ax, column, label in zip(axes, LOGS, labels):
        values = 10 ** lines[column] if column == "ILD_log10" else lines[column]
        ax.plot(values, lines["Depth"], color=BLUE, linewidth=1)
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
        if well[column].isna().all():
            ax.text(0.5, 0.5, "not recorded", transform=ax.transAxes, ha="center")
            ax.set_xticks([])
    axes[1].set_xscale("log")
    axes[1].set_xticks([1, 10, 100], ["1", "10", "100"])
    axes[1].set_xlim(min(0.5, 10 ** well["ILD_log10"].min()), max(100, 10 ** well["ILD_log10"].max()))

    strips = [("predicted", "Predicted facies")]
    if has_core:
        strips.insert(0, ("core", "Core facies"))
    for ax, (column, label) in zip(axes[5:], strips):
        shown = well.dropna(subset=[column])
        colours = np.where(shown[column] <= 4, ORANGE, BLUE)
        ax.barh(shown["Depth"], shown[column], height=0.5, color=colours)
        ax.set_xticks(range(1, 10))
        ax.set_xlim(0, 10.5)
        ax.set_xlabel(label)
    unsure = well[well["unsure"]]
    axes[-1].plot(np.full(len(unsure), 10), unsure["Depth"], "k.", markersize=3)
    axes[0].set_ylabel("Depth (ft)")
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def read_upload(file, labelled):
    """Check an uploaded well. Stops the app with a clear message if it cannot be used."""
    try:
        well = pd.read_csv(file)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("This file could not be read as a CSV.")
        st.stop()
    if "PE" not in well.columns:
        well["PE"] = np.nan
    needed = ["Depth"] + FEATURES
    missing = [column for column in needed if column not in well.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()
    well[needed] = well[needed].apply(pd.to_numeric, errors="coerce")
    well = well.dropna(subset=[column for column in needed if column != "PE"])
    if well.empty:
        st.error("No complete rows were found.")
        st.stop()
    outside = [column for column in FEATURES
               if ((well[column] < labelled[column].min()) | (well[column] > labelled[column].max())).any()]
    if outside:
        st.warning("Some values are outside the range the model learned from: " + ", ".join(outside)
                   + ". Do not trust predictions there.")
    return well.assign(core=np.nan).sort_values("Depth").reset_index(drop=True)


labelled, model, held_out, blind, unsure_below = prepare()

st.title("Lithofacies from well logs")
st.write("Predicts one of nine rock types at each half-foot of depth, using wells from the "
         "Hugoton and Panoma gas fields in Kansas.")

blind_names = sorted(blind["Well Name"].unique())
choice = st.sidebar.selectbox("Well", blind_names + sorted(held_out["Well Name"].unique()) + [UPLOAD])

if choice == UPLOAD:
    st.sidebar.write("CSV columns needed: Depth, " + ", ".join(FEATURES) + ". PE may be left out.")
    file = st.sidebar.file_uploader("Well log file", type="csv")
    st.info("The model learned from one geological setting. On wells from other fields, its "
            "predictions may be wrong.")
    if file is None:
        st.stop()
    well = add_predictions(model, read_upload(file, labelled))
elif choice in blind_names:
    st.caption("Blind test well: never used to build the model.")
    well = blind[blind["Well Name"] == choice]
else:
    st.caption("These predictions come from a model trained on the other eight wells, "
               "so this well was new to it.")
    well = held_out[held_out["Well Name"] == choice]

well = well.assign(unsure=well["gap"] < unsure_below)

columns = st.columns(4)
columns[0].metric("Samples", len(well))
if well["core"].notna().any():
    compared, exact, near = accuracy(well)
    columns[1].metric("Exactly right", f"{exact:.0%}", help=f"Of {compared} samples with a core label")
    columns[2].metric("Right or a neighbouring rock", f"{near:.0%}")
columns[3].metric("Marked 'check this'", f"{well['unsure'].mean():.0%}")

st.pyplot(plot_well(well))
st.caption("Orange: siltstone, sandstone and shale (1-4). Blue: carbonate (5-9). Black dots mark "
           "samples where the model's top two choices were close, so check them first.")
st.write("  \n".join(f"{code}. {name}" for code, name in FACIES.items()))

table = well[["Depth", "core", "predicted", "unsure"]].copy()
table["predicted rock"] = table["predicted"].map(FACIES)
table["core rock"] = table["core"].map(FACIES)
table = table[["Depth", "predicted rock", "core rock", "unsure"]]
with st.expander("Table of predictions"):
    st.dataframe(table, hide_index=True)
st.download_button("Download predictions (CSV)", table.to_csv(index=False), "predictions.csv", "text/csv")
