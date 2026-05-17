# Data

This project uses **NHAMCS** — the National Hospital Ambulatory Medical Care Survey, an annual probability-sample survey of U.S. emergency department visits run by the CDC's National Center for Health Statistics.

NHAMCS is fully public. No credentialing or data-use agreement is required. We do *not* redistribute the files in this repository — `scripts/download_data.py` fetches them from `ftp.cdc.gov` at runtime.

## What we use

Variable        | Meaning                                              | Used as
----------------|------------------------------------------------------|---------------------
`IMMEDR`        | Five-level triage immediacy (1=Immediate ... 5=Nonurgent) | **Target**
`AGE`, `AGER`   | Age (years) and age recode                           | Feature + subgroup
`SEX`           | Sex                                                  | Feature + subgroup
`RACERETH`      | Race/ethnicity recode                                | Feature + subgroup
`PAYTYPER`      | Expected payer                                       | Feature + subgroup
`ARREMS`        | Arrival mode (EMS vs. walk-in)                       | Feature
`TEMPF`, `PULSE`, `RESPR`, `BPSYS`, `BPDIAS`, `POPCT` | Vital signs | Features
`PAIN`          | Pain score (0-10)                                    | Feature
`RFV1`-`RFV5`   | Reason-for-visit (patient-reported, coded)           | Features (text-like)

NHAMCS uses negative sentinel values for missingness:

- `-9` = Blank / refused / not asked
- `-8` = Not applicable
- `-7` = Unknown

`src/data/preprocess.py` maps these to `NaN` before feature engineering.

## Years

Default download: **2019, 2020, 2021, 2022**. Pooling four years buys ~40-50k visits with enough events at the rare `IMMEDR=1` end of the scale to model. The 2020 file reflects pandemic-era casemix; we keep it and add a `year` covariate.

## Files produced

```
data/
├── raw/         NHAMCS Stata files as downloaded from CDC
├── interim/     Cleaned, year-stacked parquet
└── processed/   Final modeling matrix (train.parquet, test.parquet)
```

## Manual fallback

If the CDC FTP path changes, the files are also browsable at:
https://www.cdc.gov/nchs/ahcd/datasets_documentation_related.htm

Place the `.dta` files manually in `data/raw/` and rerun preprocessing.