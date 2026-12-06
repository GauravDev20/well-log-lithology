"""Petrophysical quality control: deduplication, washout flagging, and well filtering."""

import pandas as pd


def clean_well_logs(df: pd.DataFrame, exclude_recruit_f9: bool = True) -> pd.DataFrame:
    """Deduplicate depth samples, flag borehole washouts, and filter pseudo-wells.

    Args:
        df: Raw DataFrame loaded from facies_vectors.csv.
        exclude_recruit_f9: If True, drops the composite pseudo-well 'Recruit F9'
            to avoid cross-well duplicate leakage during blind-well validation.
    """
    cleaned = df.drop_duplicates(subset=["Well Name", "Depth"]).copy()
    cleaned = cleaned.sort_values(["Well Name", "Depth"]).reset_index(drop=True)

    # Flag probable borehole washouts while preserving valid rows
    cleaned["BadHole_Flag"] = (
        (cleaned["PHIND"] > 45.0) | (cleaned["PE"] < 1.2)
    ).astype(int)

    # Winsorize extreme washout values; keep missing PE as NaN for native tree handling
    cleaned["PHIND_clean"] = cleaned["PHIND"].clip(upper=45.0)
    cleaned["PE_raw_clean"] = cleaned["PE"].clip(lower=1.2)

    if exclude_recruit_f9:
        cleaned = cleaned[cleaned["Well Name"] != "Recruit F9"].reset_index(drop=True)

    return cleaned
