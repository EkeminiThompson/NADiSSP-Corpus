# ESPset spectral readiness report

## Modality decision

ESPset is a frequency-domain vibration dataset. The available CSV examples are spectra/features with semicolon-separated numeric values and labels, not chronological multichannel sensor histories. Frequency bins are not time steps. Row order must not be treated as a time axis, and no synthetic RUL target should be derived from row position.

The repository's alignment documentation already treats ESPset as a separate spectral fault-diagnosis task and notes that the raw ESPset dataset was not verified in the December 6 corpus audit. The temporal loader pathway must not silently reinterpret spectral vectors as vibration, motor-current, pressure, temperature and frequency time series.

## Readiness assessment

| Requirement | Status |
|---|---|
| Confirm original dataset provenance, release/version and licence | Outstanding |
| Obtain raw files and record checksums | Not verified in current repository evidence |
| Parse delimiter, decimal notation, headers, labels and metadata | Requires a dedicated spectral parser and fixtures from the official release |
| Establish frequency-bin mapping / sampling metadata | Outstanding |
| Group-disjoint split by pump/asset/operating condition | Must be defined from verified metadata |
| Frequency-domain classification baseline | Separate experiment required |
| Temporal RUL / sequence adaptation | Not supported by spectral rows alone |
| Nigerian field relevance | Requires approved local vibration spectra and independent evaluation |

## Required implementation path

- Keep spectral data in a dedicated schema and loader, separate from `Series` temporal objects.
- Preserve frequency-bin coordinates and physical units; validate monotonic frequency mapping and vector length.
- Parse labels and metadata explicitly; reject malformed rows and non-finite spectra with auditable counts.
- Split by pump/asset (not random spectrum row) to prevent leakage between correlated spectra.
- Fit scaling and feature selection on training groups only.
- Evaluate classification with group-level uncertainty; do not report RUL unless genuine run-to-failure temporal labels are available.
- Do not apply time-domain augmentation (time warp, temporal dropout, cycle-level stressor injection) to a static spectrum vector.
- Add official-source sample fixtures and parser regression tests before enabling any ESPset result in the main corpus.

## Dissertation wording

ESPset may be described as a candidate frequency-domain fault-diagnosis dataset. It must not be described as a temporal prognostics dataset or as providing RUL ground truth without separate validated temporal records.
