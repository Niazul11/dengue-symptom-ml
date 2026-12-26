# Data

These files are copied unchanged from the public Mendeley Data release (CC BY 4.0):

> Md. Niazul Islam Naim and Abir Hasan (2026). *Early detection of dengue infection using machine learning: A survey dataset from Bangladesh.* Mendeley Data, V1. https://doi.org/10.17632/t2h5528tc4.1

The full release also contains the raw extract and the data dictionary. Download those from the DOI above.

| File | Description | SHA-256 |
|---|---|---|
| `Dengue_Cleaned_Research_Data_v1.csv` | 1,018 responses × 23 columns (22 predictors and the outcome) | `f9c180cf…7a862659` |
| `Cleaning_Log.csv` | every transformation applied during cleaning, with affected response positions | `f079b706…4982b822` |
| `fixed_split.csv` | train / held-out allocation used in this repository, with group hashes (created for this analysis, not part of the Mendeley release) | `3ec60d01…b6404b8` |

`run.py` checks the first two checksums before fitting and stops if either file has changed.

## Variables

| Variable | Type | Values |
|---|---|---|
| `age` | integer | years (14–71) |
| `gender` | category | male, female |
| `district` | category | 18 districts of residence |
| `area_type` | category | urban, semi_urban, rural |
| `ever_dengue` | category | yes, no (previous dengue) |
| `household_dengue_exposure_14d` | category | yes, no, unknown (dengue case in the household or surroundings in the past 14 days) |
| `stagnant_water` | category | yes, no, unknown (stagnant water near home) |
| `fever_days` | integer | days of fever (0–16) |
| `max_temperature_f` | integer | highest temperature, °F (99–107) |
| `headache_severity` | integer | 0–10 rating |
| `retro_orbital_pain` | integer | 0–10 rating (pain behind the eyes) |
| `muscle_pain` | integer | 0–10 rating |
| `joint_pain` | integer | 0–10 rating |
| `vomiting_per_day` | integer | episodes per day (0–6) |
| `early_nausea`, `early_rash`, `early_bleeding`, `early_abdominal_pain`, `early_fatigue`, `early_appetite_loss`, `early_chills`, `early_diarrhea` | category | yes, no (symptom in the first three days) |
| `dengue_result` | outcome | Dengue Positive (630), Dengue Negative (388) |

## Note on temperature

14 values of `max_temperature_f` (12 blank and 2 invalid) were filled in the release with the full-dataset median of 103 °F. They are listed in `Cleaning_Log.csv`. All scripts here reset them to missing in memory before modelling, so imputation is learned from training data only.
