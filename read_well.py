"""Read an uploaded well (CSV or LAS) and turn its logs into the columns the model needs."""
import io
import re

import lasio
import numpy as np
import pandas as pd

# Common names for each log. Letter case, spaces, underscores and units in brackets are ignored.
NAMES = {
    "Depth": ["DEPTH", "DEPT", "DEPTHFT", "MD"],
    "GR": ["GR", "GRC", "GRD", "HGR", "ECGR", "SGR", "GAMMA", "GAMMARAY"],
    "ILD_log10": ["ILDLOG10"],
    "RT": ["RT", "ILD", "RILD", "LLD", "RLLD", "RD", "RDEP", "RESD", "AT90", "AHT90", "AF90",
           "RLA5", "RESISTIVITY", "DEEPRESISTIVITY"],
    "PHIND": ["PHIND"],
    "DeltaPHI": ["DELTAPHI"],
    "NPHI": ["NPHI", "TNPH", "NPOR", "CNPOR", "CNLS", "PHIN", "NEUTRONPOROSITY"],
    "DPHI": ["DPHI", "DPHZ", "DPOR", "PHID", "DENSITYPOROSITY"],
    "RHOB": ["RHOB", "RHOZ", "DEN", "ZDEN", "BULKDENSITY"],
    "PE": ["PE", "PEF", "PEFZ", "PDPE"],
    "NM_M": ["NMM"],
    "RELPOS": ["RELPOS"],
    "Well Name": ["WELLNAME", "WELL"],
}
EMPTY_CODES = [-999, -999.25, -9999, -9999.25, -99999]


def read_file(name, data):
    """Return the table in the file, and True if a LAS header says depth is in metres."""
    text = data.decode("utf-8-sig", errors="replace")
    if name.lower().endswith(".las"):
        las = lasio.read(io.StringIO(text))
        table, in_metres = las.df().reset_index(), las.index_unit == "M"
    else:
        table, in_metres = pd.read_csv(io.StringIO(text)), False
    return table.mask(table.isin(EMPTY_CODES)), in_metres


def find_columns(table):
    """Match the file's column names to the logs we need."""
    clean = {re.sub(r"[^A-Z0-9]", "", re.sub(r"[(\[].*", "", str(c)).upper()): c
             for c in reversed(table.columns)}
    found = {}
    for log, names in NAMES.items():
        for name in names:
            if name in clean and table[clean[name]].notna().any():
                found[log] = clean[name]
                break
    return found


def missing_logs(found):
    """List what is still needed. Porosity and resistivity can each be given in several ways."""
    missing = [log for log in ["Depth", "GR"] if log not in found]
    if not {"ILD_log10", "RT"} & set(found):
        missing.append("deep resistivity (RT, ILD, LLD or AT90)")
    if not {"PHIND", "DeltaPHI"} <= set(found):
        if "NPHI" not in found:
            missing.append("neutron porosity (NPHI)")
        if not {"DPHI", "RHOB"} & set(found):
            missing.append("density porosity (DPHI) or bulk density (RHOB)")
    return missing


def to_percent(porosity):
    """Porosity may be stored as 0.15 or as 15. The model needs 15."""
    return porosity * 100 if porosity.abs().quantile(0.95) <= 1 else porosity


def prepare_logs(table, found, depth_in_metres):
    """Build the model's columns. Returns the well and notes on every conversion made."""
    notes = []
    raw = pd.DataFrame({log: pd.to_numeric(table[column], errors="coerce")
                        for log, column in found.items() if log != "Well Name"})
    raw = raw.replace([np.inf, -np.inf], np.nan)

    well = raw[["Depth", "GR"]].copy()
    if depth_in_metres:
        well["Depth"] = well["Depth"] / 0.3048
        notes.append("Depth converted from metres to feet.")

    if "ILD_log10" in raw:
        well["ILD_log10"] = raw["ILD_log10"]
    else:
        well["ILD_log10"] = np.log10(raw["RT"].where(raw["RT"] > 0))
        notes.append("Resistivity converted to its base-10 logarithm.")

    if "PHIND" in raw and "DeltaPHI" in raw:
        well["PHIND"], well["DeltaPHI"] = raw["PHIND"], raw["DeltaPHI"]
    else:
        neutron = to_percent(raw["NPHI"])
        if "DPHI" in raw:
            density = to_percent(raw["DPHI"])
        else:
            bulk = raw["RHOB"] / 1000 if raw["RHOB"].median() > 100 else raw["RHOB"]
            density = 100 * (2.71 - bulk) / (2.71 - 1.0)
            notes.append("Density porosity calculated from bulk density, assuming limestone "
                         "(2.71 g/cc) and fresh water (1.0 g/cc).")
        well["PHIND"] = (neutron + density) / 2
        well["DeltaPHI"] = neutron - density
        notes.append("PHIND is the average of neutron and density porosity, and DeltaPHI is "
                     "neutron minus density. Both logs should be on a limestone scale.")

    if "PE" in raw:
        well["PE"] = raw["PE"]
    else:
        well["PE"] = np.nan
        notes.append("PE is missing, so the model uses the median of its training wells.")
    for column in ["NM_M", "RELPOS"]:
        if column in raw:
            well[column] = raw[column]

    complete = well.dropna(subset=["Depth", "GR", "ILD_log10", "PHIND", "DeltaPHI"])
    complete = complete.drop_duplicates("Depth").sort_values("Depth").reset_index(drop=True)
    if len(complete) < len(well):
        notes.append(f"{len(well) - len(complete)} of {len(well)} rows left out, because a log "
                     "was empty or the depth was repeated.")
    return complete, notes
