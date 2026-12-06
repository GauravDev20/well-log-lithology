"""Geological feature engineering: petrophysical transforms and depth context."""

import numpy as np
import pandas as pd

EXCLUDE_META_AND_RAW = {
    "Facies",
    "Facies_Name",
    "Well Name",
    "Depth",
    "Formation",
    "PE",
    "PHIND",
}


def engineer_geological_features(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create petrophysical ratios, within-well z-scores, and vertical bed windows."""
    df_feat = df_clean.sort_values(["Well Name", "Depth"]).reset_index(drop=True).copy()

    # Right-skewed GR log transform preserves real marker beds (GR > 200 API)
    df_feat["GR_log"] = np.log1p(df_feat["GR"])
    df_feat["DeltaPHI_PHIND_ratio"] = df_feat["DeltaPHI"] / (df_feat["PHIND_clean"] + 1.0)
    df_feat["Formation_code"] = df_feat["Formation"].astype("category").cat.codes

    grp = df_feat.groupby("Well Name", sort=False)
    for col in ["GR_log", "ILD_log10", "PHIND_clean"]:
        df_feat[f"{col}_well_z"] = grp[col].transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-6)
        )

    context_cols = ["GR_log", "ILD_log10", "PHIND_clean", "DeltaPHI"]
    for col in context_cols:
        df_feat[f"{col}_diff_up"] = grp[col].diff(1).fillna(0.0)
        df_feat[f"{col}_diff_dn"] = grp[col].diff(-1).fillna(0.0)
        for win in (5, 11):
            df_feat[f"{col}_roll{win}_mean"] = grp[col].transform(
                lambda s, w=win: s.rolling(window=w, center=True, min_periods=1).mean()
            )
            df_feat[f"{col}_roll{win}_std"] = grp[col].transform(
                lambda s, w=win: s.rolling(window=w, center=True, min_periods=1).std()
            ).fillna(0.0)

    feature_cols = [c for c in df_feat.columns if c not in EXCLUDE_META_AND_RAW]
    return df_feat, feature_cols
