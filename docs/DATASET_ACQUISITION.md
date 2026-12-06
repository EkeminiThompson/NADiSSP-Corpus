# Reproducible dataset acquisition

**Last checked:** 6 December 2026  
**Target environment:** GitHub Codespaces / Linux, from the repository root.

This document records the acquisition route used to build the corrected NADiSSP v7/v7c corpora. Raw data are downloaded into `data/raw/` and are intentionally excluded from Git.

## One-command acquisition

Run from the repository root:

```bash
python scripts/download_datasets.py --all
```

The command acquires the three public sources and inventories ESPset. It does not place raw data in Git. The 3W source is approximately multi-gigabyte; allow sufficient Codespaces disk space and network time.

To run a single source independently (useful when a network download fails):

```bash
python scripts/download_datasets.py --only cmapss
python scripts/download_datasets.py --only ai4i
python scripts/download_datasets.py --only 3w
python scripts/download_datasets.py --only espset
```

To verify already acquired files without downloading:

```bash
python scripts/download_datasets.py --verify
```

The script processes each selected dataset independently and returns a non-zero exit code if an acquisition or verification fails. A failed source can be retried by running its `--only` command again. Completed files are retained; a partial archive is removed and downloaded again.

## Dataset-specific provenance and checks

### NASA C-MAPSS FD001–FD004

- Provider: NASA Ames Prognostics Center of Excellence.
- Download archive: [Zenodo record 15346912](https://zenodo.org/records/15346912), which hosts the NASA PCoE `CMAPSSData.zip`.
- Direct file: `https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1`.
- Destination: `data/raw/CMAPSS/`.
- Archive MD5: `79a22f36e80606c69d0e9e4da5bb2b7a`.
- Expected files: `train_FD001.txt` through `train_FD004.txt`, `test_FD001.txt` through `test_FD004.txt`, and `RUL_FD001.txt` through `RUL_FD004.txt`.

The archive checksum is checked before extraction. Extraction accepts only the 12 expected data files. Verification checks that all 12 are present and non-empty. The acquisition script intentionally does not invent per-file checksums that were not recorded in the original Codespaces acquisition.

### AI4I 2020

- Provider: UCI Machine Learning Repository, dataset 601.
- Dataset record: [UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).
- Direct archive: `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip`.
- Destination: `data/raw/AI4I/ai4i2020.csv`.
- CSV SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`.
- Expected shape: 10,000 data rows × 14 columns.

The extracted CSV is checked against the recorded SHA-256 and its row/column count. UCI identifies this dataset as CC BY 4.0; cite the dataset and attribute UCI when reusing it.

### Petrobras 3W 2.0.0

- Provider: Petrobras, [official 3W repository](https://github.com/petrobras/3W).
- Dataset version: `2.0.0`.
- Acquisition commit used for the corrected corpus: `bfa7a6480c16fc14c81e64a5139080a1c6b80980`.
- Destination: `data/raw/3W/`.
- Acquisition: sparse Git clone, then checkout of the recorded commit and sparse-checkout of `dataset/` only.

The script pins the repository commit rather than following a moving `main` branch. Verification checks the exact Git commit, `dataset.ini` version and presence of Parquet instances. The upstream 3W dataset files are licensed CC BY 4.0; retain attribution and consult the upstream release notes before changing versions.

### ESPset v3

- Provider: Mendeley Data, [ESPset Version 3](https://data.mendeley.com/datasets/m268jsw339/3).
- DOI: [10.17632/m268jsw339.3](https://doi.org/10.17632/m268jsw339.3).
- Related project code: [NINFA-UFES/ESPset](https://github.com/NINFA-UFES/ESPset).
- Licence: CC BY 4.0; cite the dataset and retain attribution.
- Files: `spectrum.zip` (about 110 MB) and `features.zip` (about 258 KB), downloaded through the public Mendeley Data API.
- Destination: `data/raw/ESPset/spectrum.csv` and `data/raw/ESPset/features.csv`.

The acquisition script queries the Version 3 file metadata, downloads both archive files, verifies each archive against the SHA-256 published by Mendeley, and extracts the expected CSV. It then validates the published dimensions: 6,032 spectra with 12,103 frequency bins, and 6,032 feature/label rows plus the CSV header. Run `python scripts/download_datasets.py --only espset` to acquire ESPset alone, or use `--all` to acquire all four datasets.

**Scientific boundary:** ESPset contains frequency-domain vibration spectra and derived features, not temporal sensor histories. It remains a separate spectral experiment and must not be silently treated as time-series trajectories or assigned RUL labels.

## Expected local layout

```text
data/raw/
├── CMAPSS/
│   ├── train_FD001.txt ... train_FD004.txt
│   ├── test_FD001.txt  ... test_FD004.txt
│   └── RUL_FD001.txt   ... RUL_FD004.txt
├── AI4I/
│   └── ai4i2020.csv
├── 3W/
│   └── dataset/
│       ├── dataset.ini
│       └── 0/ ... 9/  (Parquet instances)
└── ESPset/
    ├── spectrum.csv
    └── features.csv
```

## Recovery and troubleshooting

- **Network interruption:** rerun the same `--only` command. Incomplete `.part` files are discarded and the download is retried.
- **Existing CMAPSS/AI4I archive:** the script reuses a non-empty archive and validates it. If its checksum is wrong, move it out of `data/raw/` and rerun the acquisition command.
- **Existing 3W clone:** the script fetches and checks out the pinned commit. If `data/raw/3W` exists but is not a Git clone, the script refuses to overwrite it.
- **Disk space:** the 3W repository is large. Check `df -h` before starting; do not store a second full copy if a verified clone already exists.
- **ESPset missing:** this is reported as user-supplied/not present; obtain the original files from their legitimate source and preserve the original provenance.

## Dataset roles in this dissertation

| Dataset | Role | Not to claim |
|---|---|---|
| CMAPSS FD001–FD004 | Main temporal source and RUL benchmark | Real Nigerian operational telemetry |
| 3W 2.0.0 | Temporal event classification and domain heterogeneity | RUL ground truth |
| AI4I 2020 | Separate static/tabular classification experiment | Temporal history or RUL |
| ESPset | Separate frequency-domain experiment | Time series or RUL |

After acquisition, build the corrected corpora using the documented v7 and v7c preparation commands. Dataset acquisition is not the same as corpus construction, and the two corpora must retain their separate fingerprints and audit records.
