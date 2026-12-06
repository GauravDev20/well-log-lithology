# Dataset Documentation — Hugoton & Panoma Gas Field Well Logs

## Source
* **Origin:** University of Kansas / SEG 2016 Machine Learning Contest (`facies_vectors.csv`)
* **Repository:** https://github.com/seg/2016-ml-contest
* **Raw URL:** `https://raw.githubusercontent.com/seg/2016-ml-contest/master/facies_vectors.csv`
* **Scale:** `4,149` depth rows (`0.5 ft` sampling) across `10` wells (`9` genuine wells + `1` composite pseudo-well `Recruit F9`).

To download manually into `data/raw/facies_vectors.csv`, run:
```bash
python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/seg/2016-ml-contest/master/facies_vectors.csv', 'data/raw/facies_vectors.csv')"
```
*(Or run `python -m src.run_pipeline`, which downloads it automatically if missing.)*

---

## Wireline Curves & Features

| Column | Description | Notes |
| :--- | :--- | :--- |
| `Well Name` | Well identifier | 9 real wells + `Recruit F9` |
| `Depth` | Measured depth (ft) | `2573.5` to `3138.0` ft |
| `Formation` | Stratigraphic unit | e.g., `B1 SH`, `B5 LM`, `C LM` |
| `GR` | Gamma Ray (API) | High in shales/condensed beds |
| `ILD_log10` | Log10 Deep Induction Resistivity | Hydrocarbon / tight carbonate indicator |
| `PHIND` | Average Neutron-Density Porosity (%) | Contains washout spikes (`> 45%`) |
| `DeltaPHI` | Neutron minus Density Porosity (%) | Clay & lithology indicator |
| `PE` | Photoelectric Factor (barns/electron) | Missing in `ALEXANDER D` (466), `KIMZEY A` (439), `Recruit F9` (12) |
| `NM_M` | Depositional Environment | `1` = Nonmarine, `2` = Marine |
| `RELPOS` | Relative position in cycle | `0.0` to `1.0` |

---

## Target Variable: 9 Geological Facies (`Facies`)

| Code | Short | Full Name | Environment | Adjacent Neighbors |
| :---: | :---: | :--- | :--- | :--- |
| `1` | `SS` | Nonmarine Sandstone | Continental | `SS, CSiS` |
| `2` | `CSiS` | Nonmarine Coarse Siltstone | Continental | `SS, CSiS, FSiS` |
| `3` | `FSiS` | Nonmarine Fine Siltstone | Continental | `CSiS, FSiS` |
| `4` | `SiSh` | Marine Siltstone and Shale | Marine | `SiSh, MS` |
| `5` | `MS` | Mudstone (Limestone) | Marine | `SiSh, MS, WS` |
| `6` | `WS` | Wackestone (Limestone) | Marine | `MS, WS, D, PS` |
| `7` | `D` | Dolomite | Marine | `WS, D, PS` |
| `8` | `PS` | Packstone-Grainstone (Limestone) | Marine | `WS, D, PS, BS` |
| `9` | `BS` | Phylloid-Algal Bafflestone | Marine | `PS, BS` |
