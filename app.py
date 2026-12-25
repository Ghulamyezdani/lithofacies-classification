"""Streamlit app: predicted rock types and a log interpretation for one well."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from facies import (BASE, FACIES, FEATURES, LOGS, accuracy, add_predictions, load_blind_wells,
                    load_labelled_wells, predict_labelled_wells, train_model)
from interpret import add_rock_properties, find_better_rock, find_layers, sample_step, write_report
from read_well import find_columns, missing_logs, prepare_logs, read_file

ORANGE, BLUE, GREEN = "#eb6834", "#2a78d6", "#1baf7a"
UPLOAD = "Upload a new well"
TEMPLATE = "Depth,GR,RT,NPHI,DPHI,PE\n"

st.set_page_config(page_title="Lithofacies from well logs", layout="wide")


@st.cache_resource(show_spinner="Downloading the data and training the models...")
def prepare():
    labelled = load_labelled_wells()
    models = {}
    for name, features in [("all", FEATURES), ("logs", LOGS)]:
        model = train_model(labelled, features)
        held_out = predict_labelled_wells(labelled, features)
        # The least clear quarter of held-out samples was right much less often (notebook 5)
        models[name] = model, held_out, held_out["gap"].quantile(0.25)
    blind = add_predictions(models["all"][0], load_blind_wells())
    return labelled, models, blind


def break_gaps(well):
    """Insert empty rows at both ends of each gap, so nothing is drawn across it."""
    step = sample_step(well)
    after_gap = well["Depth"].diff() > 1.5 * step
    starts = well.loc[after_gap.shift(-1, fill_value=False), "Depth"] + step / 2
    ends = well.loc[after_gap, "Depth"] - step / 2
    return pd.concat([well, pd.DataFrame({"Depth": pd.concat([starts, ends])})]).sort_values("Depth")


def plot_well(well, better):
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
    for row in better.itertuples():
        axes[2].axhspan(row.top_ft, row.base_ft, color=GREEN, alpha=0.3, linewidth=0)

    strips = [("predicted", "Predicted facies")]
    if has_core:
        strips.insert(0, ("core", "Core facies"))
    for ax, (column, label) in zip(axes[5:], strips):
        for colour, chosen in [(ORANGE, lines[column] <= 4), (BLUE, lines[column] >= 5)]:
            ax.fill_betweenx(lines["Depth"], 0, lines[column].where(chosen, 0), step="mid",
                             color=colour, linewidth=0)
        ax.set_xticks(range(1, 10))
        ax.set_xlim(0, 10.5)
        ax.set_xlabel(label)
    unsure = well[well["unsure"]]
    axes[-1].plot(np.full(len(unsure), 10), unsure["Depth"], "k.", markersize=3)
    axes[0].set_ylabel("Depth (ft)")
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def load_upload():
    """Read an uploaded well. Stops the app with a clear message if it cannot be used."""
    st.info("The rock types were learned from Kansas gas wells. In another field they may be wrong, "
            "so check them against core or cuttings. The shale, porosity and resistivity "
            "readings do not depend on the model.")
    with st.expander("What the file needs", expanded=True):
        st.markdown(
            "A **CSV or LAS** file with these logs. Common names such as DEPT, ILD, LLD, AT90 and "
            "PEF are recognised.\n"
            "- Depth\n- Gamma ray (GR)\n- Deep resistivity, in ohm-m\n"
            "- Neutron porosity (NPHI), on a limestone scale\n"
            "- Density porosity (DPHI) or bulk density (RHOB)\n- PE, if you have it\n\n"
            f"To try it, save this [example file]({BASE}validation_data_nofacies.csv). On a phone, press "
            "and hold the link, then choose Download link.")
        st.download_button("Download an empty CSV template", TEMPLATE, "well_template.csv", "text/csv")
    # No type filter: some phones hide .las files when one is set
    file = st.file_uploader("Well log file (.csv or .las)")
    if file is None:
        st.stop()
    try:
        table, in_metres = read_file(file.name, file.getvalue())
        found = find_columns(table)
    except Exception:  # damaged files fail in many different ways
        st.error("This file could not be read as a CSV or LAS file.")
        st.stop()
    missing = missing_logs(found)
    if missing:
        st.error("These logs are missing or empty: " + ", ".join(missing) + ". Columns in the file: "
                 + ", ".join(map(str, table.columns)))
        st.stop()

    if "Well Name" in found:
        names = table[found["Well Name"]].dropna().unique()
        if len(names) > 1:
            table = table[table[found["Well Name"]] == st.selectbox("Well in this file", names)]
            found = find_columns(table)
            if missing_logs(found):
                st.error("This well has no values for: " + ", ".join(missing_logs(found)))
                st.stop()
    unit = st.radio("Depth unit", ["feet", "metres"], index=int(in_metres), horizontal=True)
    well, notes = prepare_logs(table, found, unit == "metres")
    if len(well) < 20:
        st.error("Fewer than 20 complete rows were found, which is too few to interpret.")
        st.stop()
    with st.expander("How the file was read"):
        st.write("Columns used: " + ", ".join(f"{log} from '{column}'" for log, column in found.items()))
        for note in notes:
            st.write("- " + note)

    top, base = float(well["Depth"].min()), float(well["Depth"].max())
    chosen = st.slider("Depth range to study (ft)", top, base, (top, base))
    well = well[well["Depth"].between(*chosen)].reset_index(drop=True)
    if len(well) < 20:
        st.error("Choose a longer depth range, with at least 20 samples.")
        st.stop()
    return well.assign(core=np.nan)


def warn_outside(well, inputs):
    """Say how much of the well lies outside what the model has seen."""
    low, high = labelled[inputs].min(), labelled[inputs].max()
    outside = (well[inputs] < low) | (well[inputs] > high)
    if outside.any(axis=None):
        parts = [f"{column} ({share:.0%})" for column, share in outside.mean().items() if share > 0]
        st.warning(f"{outside.any(axis=1).mean():.0%} of samples have a value outside the range the model "
                   "learned from: " + ", ".join(parts) + ". Do not trust predicted rocks there.")


labelled, models, blind = prepare()
model, held_out, unsure_below = models["all"]

st.title("Lithofacies from well logs")
st.write("Predicts one of nine rock types at each depth and writes a short log interpretation. "
         "Pick a Kansas well, or upload a new one.")

blind_names = sorted(blind["Well Name"].unique())
choice = st.selectbox("Well", blind_names + sorted(held_out["Well Name"].unique()) + [UPLOAD])

if choice == UPLOAD:
    well = load_upload()
    has_geology = {"NM_M", "RELPOS"} <= set(well.columns) and well[["NM_M", "RELPOS"]].notna().all(axis=None)
    if not has_geology:
        model, logs_held_out, unsure_below = models["logs"]
        compared, exact, near = accuracy(logs_held_out)
        st.caption(f"This file has no NM_M and RELPOS, so a model using only the five logs is used. On "
                   f"unseen Kansas wells it was exactly right for {exact:.0%} of samples, against "
                   f"{accuracy(held_out)[1]:.0%} for the full model.")
    warn_outside(well, list(model.feature_names_in_))
    well = add_predictions(model, well)
elif choice in blind_names:
    st.caption("Blind test well: never used to build the model.")
    well = blind[blind["Well Name"] == choice]
else:
    st.caption("These predictions come from a model trained on the other eight wells, "
               "so this well was new to it.")
    well = held_out[held_out["Well Name"] == choice]

well = well.sort_values("Depth").reset_index(drop=True)
well = well.assign(unsure=well["gap"] < unsure_below)

with st.expander("Interpretation settings"):
    st.write("The gamma ray lines start at the 5th and 95th percentile of this well. The cutoffs are "
             "examples, so change them to suit the field.")
    settings = st.columns(4)
    clean_gr = settings[0].number_input("Clean GR line (API)", value=float(round(well["GR"].quantile(0.05), 1)))
    shale_gr = settings[1].number_input("Shale GR line (API)", value=float(round(well["GR"].quantile(0.95), 1)))
    vsh_max = settings[2].number_input("Highest shale volume", 0.0, 1.0, 0.3, 0.05)
    phi_min = settings[3].number_input("Lowest porosity (%)", 0.0, 39.0, 8.0, 1.0)
if shale_gr <= clean_gr:
    st.error("The shale line must be higher than the clean line.")
    st.stop()

well = add_rock_properties(well, clean_gr, shale_gr)
layers = find_layers(well)
better = find_better_rock(well, vsh_max, phi_min)
report = write_report(well, layers, better, vsh_max, phi_min)

columns = st.columns(4)
columns[0].metric("Samples", len(well))
if well["core"].notna().any():
    compared, exact, near = accuracy(well)
    columns[1].metric("Exactly right", f"{exact:.0%}", help=f"Of {compared} samples with a core label")
    columns[2].metric("Right or a neighbouring rock", f"{near:.0%}")
columns[3].metric("Marked 'check this'", f"{well['unsure'].mean():.0%}")

logs_tab, report_tab, table_tab = st.tabs(["Logs and rock types", "Interpretation", "Tables"])

with logs_tab:
    figure = plot_well(well, better)
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Orange: siltstone, sandstone and shale (1-4). Blue: carbonate (5-9). Green bands: better "
               "reservoir rock. Black dots: the model's top two choices were close, so check these first.")
    st.write("  \n".join(f"{code}. {name}" for code, name in FACIES.items()))

with report_tab:
    st.caption("Written by fixed rules from the numbers in this well. A geologist should check it.")
    for heading, lines in report.items():
        st.subheader(heading)
        st.markdown("\n".join("- " + line for line in lines))
    text = "\n\n".join(heading + "\n" + "\n".join("- " + line for line in lines)
                       for heading, lines in report.items())
    st.download_button("Download interpretation (text)", text, "interpretation.txt", "text/plain")

with table_tab:
    st.write("**Layers** (median log values)")
    st.dataframe(layers.round(2), hide_index=True)
    st.write("**Better reservoir rock**")
    if better.empty:
        st.write("None with these cutoffs.")
    else:
        st.dataframe(better.round(2), hide_index=True)
    samples = pd.DataFrame({"Depth": well["Depth"], "predicted rock": well["predicted"].map(FACIES),
                            "core rock": well["core"].map(FACIES), "check this": well["unsure"],
                            "shale volume": well["VSH"].round(2)})
    st.write("**Every sample**")
    st.dataframe(samples, hide_index=True)
    st.download_button("Download predictions (CSV)", samples.to_csv(index=False), "predictions.csv", "text/csv")
