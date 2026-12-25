"""Log interpretation with fixed rules, as in notebook 3. No machine learning here."""
import numpy as np
import pandas as pd

from facies import FACIES

GR_CUTOFF = 55        # API, carbonate below this (notebook 3)
BAD_POROSITY = 40     # %, readings above this are probably washed-out hole
HIGH_PE = 6           # b/e, clearly above pure calcite (5.08)
HIGH_GR = 150         # API, unusually high for a carbonate


def sample_step(well):
    """Usual distance between samples, in feet."""
    return well["Depth"].diff().median() if len(well) > 1 else 0.5


def add_rock_properties(well, clean_gr, shale_gr):
    """Shale volume from gamma ray, and resistivity in ohm-m."""
    index = (well["GR"] - clean_gr) / (shale_gr - clean_gr)
    return well.assign(VSH=index.clip(0, 1), RT=10 ** well["ILD_log10"],
                       carbonate=well["predicted"] >= 5)


def number_blocks(well, flag):
    """Give each unbroken run of equal flags its own number. A depth gap also starts a new run."""
    gap = well["Depth"].diff() > 1.5 * sample_step(well)
    return ((flag != flag.shift()) | gap).cumsum()


def summarise(well, blocks, step):
    """One row per block: depths, main predicted rock and median logs."""
    table = well.groupby(blocks).agg(
        top_ft=("Depth", "min"), base_ft=("Depth", "max"), samples=("Depth", "size"),
        main_rock=("predicted", lambda s: FACIES[s.mode()[0]]), GR=("GR", "median"),
        VSH=("VSH", "median"), PHIND=("PHIND", "median"), PE=("PE", "median"), RT=("RT", "median"))
    table.insert(2, "thickness_ft", table.pop("samples") * step)
    return table


def find_layers(well):
    """Split the well into carbonate and siliciclastic layers, smoothing over about 5 ft."""
    window = max(1, int(5 / sample_step(well)) // 2 * 2 + 1)
    smooth = well["carbonate"].astype(float).rolling(window, center=True, min_periods=1).median() >= 0.5
    blocks = number_blocks(well, smooth)
    table = summarise(well, blocks, sample_step(well))
    table.insert(3, "group", np.where(smooth.groupby(blocks).first(), "Carbonate", "Siliciclastic"))
    return table.reset_index(drop=True)


def find_better_rock(well, vsh_max, phi_min, min_thickness=2):
    """Intervals with little shale and enough porosity, at least 2 ft thick."""
    keep = (well["VSH"] < vsh_max) & well["PHIND"].between(phi_min, BAD_POROSITY)
    if not keep.any():
        return pd.DataFrame()
    table = summarise(well[keep], number_blocks(well, keep)[keep], sample_step(well))
    return table[table["thickness_ft"] >= min_thickness].reset_index(drop=True)


def write_report(well, layers, better, vsh_max, phi_min):
    """Turn the numbers into sentences. Each sentence comes from a fixed rule."""
    step = sample_step(well)
    report = {}

    share = well["carbonate"].mean()
    common = well["predicted"].map(FACIES).value_counts(normalize=True).head(3)
    lines = [f"The logs cover {well['Depth'].min():.1f} to {well['Depth'].max():.1f} ft "
             f"({len(well)} samples).",
             f"The model predicts {share:.0%} carbonate and {1 - share:.0%} siliciclastic rock, "
             f"in {len(layers)} layers.",
             "Most common predicted rocks: "
             + ", ".join(f"{rock.lower()} ({part:.0%})" for rock, part in common.items()) + "."]
    agree = ((well["GR"] < GR_CUTOFF) == well["carbonate"]).mean()
    lines.append(f"A simple gamma ray cutoff of {GR_CUTOFF} API agrees with the model's "
                 f"carbonate or siliciclastic call in {agree:.0%} of samples.")
    report["Overall pattern"] = lines

    rule = f"shale volume below {vsh_max:g} and porosity from {phi_min:g}% to {BAD_POROSITY}%"
    if better.empty:
        lines = [f"No interval at least 2 ft thick has {rule}."]
    else:
        best = better.loc[better["thickness_ft"].idxmax()]
        lines = [f"{len(better)} intervals, {better['thickness_ft'].sum():.1f} ft in total, have {rule}.",
                 f"The thickest is {best['top_ft']:.1f} to {best['base_ft']:.1f} ft: "
                 f"{best['thickness_ft']:.1f} ft, median porosity {best['PHIND']:.0f}%, shale volume "
                 f"{best['VSH']:.2f}, mostly predicted as {best['main_rock'].lower()}."]
        low, high = well["RT"].quantile([0.25, 0.75])
        if best["RT"] <= low:
            lines.append(f"Its resistivity is low for this well ({best['RT']:.1f} ohm-m). Porous "
                         "rock with low resistivity may hold salty water, so do not call it a gas zone.")
        elif best["RT"] >= high:
            lines.append(f"Its resistivity is high for this well ({best['RT']:.1f} ohm-m). That can "
                         "mean oil or gas, but fresh water or tight streaks can do the same.")
        else:
            lines.append(f"Its resistivity is ordinary for this well ({best['RT']:.1f} ohm-m), so it "
                         "gives no clear sign of the fluid.")
    report["Better reservoir rock"] = lines

    good_hole = well["PHIND"] <= BAD_POROSITY
    checks = [
        (~good_hole, f"porosity reads above {BAD_POROSITY}%. This is probably washed-out hole. "
                     "A caliper log would confirm it."),
        (well["PE"] > HIGH_PE, f"PE is above {HIGH_PE}, higher than pure calcite (5.08). Barite in "
                               "the mud may be the cause."),
        ((well["GR"] > HIGH_GR) & well["carbonate"], f"GR is above {HIGH_GR} API in rock predicted as "
         "carbonate. Uranium or clay could explain it. A spectral gamma ray log would tell them apart."),
        ((well["DeltaPHI"] < 0) & good_hole, "neutron reads below density. Gas can do this, and so can "
         "clean quartz sandstone on a limestone scale."),
    ]
    lines = [f"In {flag.sum() * step:.1f} ft (first at {well.loc[flag, 'Depth'].min():.1f} ft), {meaning}"
             for flag, meaning in checks if flag.any()]
    report["Depths to check"] = lines or ["None of the four log checks found a problem."]

    report["What this does not say"] = [
        "Water saturation and pay are not calculated, because formation water resistivity is not known.",
        "Shale volume comes from gamma ray alone, so radioactive sandstone or uranium makes it too high."]
    return report
