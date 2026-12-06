"""Load the SEG 2016 Hugoton & Panoma well-log dataset and facies metadata."""

from pathlib import Path
import urllib.request
import pandas as pd

SEG_2016_URL = (
    "https://raw.githubusercontent.com/seg/2016-ml-contest/master/facies_vectors.csv"
)

FACIES_LABELS = {
    1: "SS (Nonmarine Sandstone)",
    2: "CSiS (Coarse Siltstone)",
    3: "FSiS (Fine Siltstone)",
    4: "SiSh (Marine Siltstone & Shale)",
    5: "MS (Mudstone)",
    6: "WS (Wackestone)",
    7: "D (Dolomite)",
    8: "PS (Packstone-Grainstone)",
    9: "BS (Phylloid-Algal Bafflestone)",
}

SHORT_LABELS = ["SS", "CSiS", "FSiS", "SiSh", "MS", "WS", "D", "PS", "BS"]

ADJACENT_FACIES = {
    1: {1, 2},
    2: {1, 2, 3},
    3: {2, 3},
    4: {4, 5},
    5: {4, 5, 6},
    6: {5, 6, 7, 8},
    7: {6, 7, 8},
    8: {6, 7, 8, 9},
    9: {8, 9},
}


def load_facies_data(raw_csv_path: Path | None = None) -> pd.DataFrame:
    """Load facies_vectors.csv from disk, downloading from GitHub if missing."""
    if raw_csv_path is None:
        raw_csv_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "facies_vectors.csv"

    if not raw_csv_path.exists():
        raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SEG_2016_URL, raw_csv_path)

    df = pd.read_csv(raw_csv_path)
    df["Facies_Name"] = df["Facies"].map(FACIES_LABELS)
    return df
