from pathlib import Path

import numpy as np
import pandas as pd

ERROR_COLS = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Max", "Flow IAT Min", "Fwd IAT Min",
    "Fwd Header Length", "Bwd Header Length", "min_seg_size_forward",
]
TINY_CLASSES = ["Heartbleed", "Infiltration", "Web Attack - Sql Injection"]
WEB_ATTACK_MAP = {
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
}


def load_raw(raw_dir="data/raw") -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSVs in {raw_dir}")
    df = pd.concat((pd.read_csv(f, encoding="latin-1") for f in files), ignore_index=True)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].str.replace(
        r"Web Attack.*?(Brute Force|XSS|Sql Injection)", r"Web Attack - \1", regex=True)
    return df


def clean_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Same steps as the notebook."""
    d = df.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()

    nunique = d.nunique()
    d = d.drop(columns=nunique[nunique <= 1].index.tolist())

    if "Fwd Header Length.1" in d.columns:
        assert (d["Fwd Header Length"] == d["Fwd Header Length.1"]).all()
        d = d.drop(columns="Fwd Header Length.1")

    bad = (d[ERROR_COLS] < 0).any(axis=1)
    d = d[~(bad & ~d["Label"].isin(TINY_CLASSES))].copy()
    d[ERROR_COLS] = d[ERROR_COLS].mask(d[ERROR_COLS] < 0, 0)

    d = d.drop(columns="Destination Port").drop_duplicates()
    d["Label"] = d["Label"].replace(WEB_ATTACK_MAP)
    return d.drop_duplicates()


def prepare_inference(df: pd.DataFrame, features: list[str]):
    """
    Serving-time preprocessing. Rows can't be dropped here, so inf/NaN become 0
    and the row is flagged. Returns (X, undefined_mask).
    """
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing[:5]}")
    X = df[features].astype("float64").replace([np.inf, -np.inf], np.nan)
    undefined = X.isna().any(axis=1).to_numpy()
    X = X.fillna(0.0)
    err = [c for c in ERROR_COLS if c in features]
    X[err] = X[err].clip(lower=0)
    return X, undefined