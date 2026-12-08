import numpy as np
import pandas as pd
import pytest

from src.preprocessing import prepare_inference

FEATURES = ["Flow Duration", "Flow Bytes/s", "Init_Win_bytes_forward"]


def test_inf_and_nan_become_zero_and_flagged():
    df = pd.DataFrame({"Flow Duration": [0, 5], "Flow Bytes/s": [np.inf, 1.0],
                       "Init_Win_bytes_forward": [10, np.nan]})
    X, undefined = prepare_inference(df, FEATURES)
    assert X.isna().sum().sum() == 0
    assert undefined.tolist() == [True, True]


def test_negatives_clipped_but_window_marker_kept():
    df = pd.DataFrame({"Flow Duration": [-5], "Flow Bytes/s": [1.0],
                       "Init_Win_bytes_forward": [-1]})
    X, _ = prepare_inference(df, FEATURES)
    assert X["Flow Duration"].iloc[0] == 0
    assert X["Init_Win_bytes_forward"].iloc[0] == -1


def test_missing_feature_raises():
    with pytest.raises(ValueError):
        prepare_inference(pd.DataFrame({"Flow Duration": [1]}), FEATURES)