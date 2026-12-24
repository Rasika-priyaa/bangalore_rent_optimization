"""Step 1 - load the Kaggle rent CSV, keep Bangalore, clean and engineer listing features."""
import re
import numpy as np
import pandas as pd
from .config import RAW_CSV

_ACRONYMS = {"Btm": "BTM", "Hsr": "HSR", "Hbr": "HBR", "Hal": "HAL", "Kr": "KR", "Rt": "RT"}


def normalize_locality(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s)).strip(" ,")
    s = s.title()
    s = re.sub(r"\bJp\b", "J P", s)
    for k, v in _ACRONYMS.items():
        s = re.sub(rf"\b{k}\b", v, s)
    return s


def parse_floor(text):
    """'3 out of 4' -> (3, 4); 'Ground out of 16' -> (0, 16); 'Upper Basement' -> (-1, nan)."""
    t = str(text).strip().lower()
    names = {"ground": 0, "upper basement": -1, "lower basement": -2}
    m = re.match(r"^(ground|upper basement|lower basement|\d+)(?:\s+out of\s+(\d+))?$", t)
    if not m:
        return np.nan, np.nan
    f = names.get(m.group(1), None)
    f = int(m.group(1)) if f is None else f
    return f, (int(m.group(2)) if m.group(2) else np.nan)


def load_clean():
    df = pd.read_csv(RAW_CSV)
    n0 = int((df["City"] == "Bangalore").sum())
    df = df[df["City"] == "Bangalore"].copy()
    df["Posted On"] = pd.to_datetime(df["Posted On"])
    df["Locality"] = df["Area Locality"].map(normalize_locality)
    # Broader neighbourhood = last comma part ("Jp Nagar Phase 7, J P Nagar" -> "J P Nagar")
    df["Neighbourhood"] = df["Locality"].str.split(",").str[-1].str.strip()
    fl = df["Floor"].map(parse_floor)
    df["floor_no"] = [a for a, _ in fl]
    df["total_floors"] = [b for _, b in fl]
    df["floor_ratio"] = df["floor_no"] / df["total_floors"].replace(0, np.nan)
    df["rent_per_sqft"] = df["Rent"] / df["Size"]

    ok = (
        df["Rent"].between(3_000, 300_000)
        & df["Size"].between(200, 5_000)
        & df["rent_per_sqft"].between(3, 150)
    )
    report = {"bangalore_rows": n0, "kept": int(ok.sum()), "dropped_outliers": int((~ok).sum())}
    df = df[ok].drop_duplicates().reset_index(drop=True)
    report["kept_after_dedup"] = len(df)
    return df, report
