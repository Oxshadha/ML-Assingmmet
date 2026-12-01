# Data Card: Smart-Meter Load Signatures and AC Ownership (Sri Lanka)

## Source
- **Derived from:** *Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)*, by C. Algama, I. Fernando, M. Chandana, D. Dissanayake, N. Habaragamuwa, P. Ranage, J. Ramos and K. Amarasinghe (LIRNEasia et al.). IEEE DataPort, 2025. DOI: [10.21227/n1dk-q860](https://dx.doi.org/10.21227/n1dk-q860)
- **Licence:** CC BY 4.0. This derived dataset is shared under the same licence, with attribution to the authors above.
- **Raw inputs:** 45.6 million 15-minute smart-meter readings from 2,938 Lanka Electricity Company (LECO) meters (1 Oct 2023 – 23 Dec 2024), and the RECON-SL household survey (AC roster, wave 1 to wave 3).
- **Processing code:** [`src/ingest.py`](../src/ingest.py), [`src/features.py`](../src/features.py), [`src/build_dataset.py`](../src/build_dataset.py). Each cleaning choice is justified in notebooks 01–04.

## Files
| File | Rows | Description |
|---|---|---|
| `processed/smart_meter_ac_features.csv` | 2,895 meters | one row per meter: 25 load-signature features, survey label and split |
| `demo/demo_readings.parquet` | 176,144 readings | raw 15-minute readings of 12 example meters, used by the app |

## What one row is
One **smart meter (home)**. The features summarise all of its complete days, i.e. days with at least 90 of 96 readings, after dropping readings above 15 kW. There are 1,417 labelled homes (1,135 train, 282 test) and 1,478 meters without a survey.

## Columns
| Column | Meaning |
|---|---|
| `household_ID` | anonymised RECON-SL ID |
| `n_days` | complete days used |
| `mean_kw`, `std_kw`, `p95_kw`, `p99_kw` | average, variability, high-load and peak power |
| `night_kw`, `evening_kw`, `day_kw` | mean power for 22:00–05:00, 18:00–22:00 and 10:00–16:00 |
| `night_share_gt1kw`, `night_share_gt1_5kw`, `evening_share_gt1kw`, `evening_share_gt1_5kw` | share of 15-minute intervals above 1 kW / 1.5 kW |
| `night_kw_hot`, `night_kw_cool`, `night_hot_minus_cool` | night power in Mar–May and Nov–Jan, and the seasonal rise |
| `night_to_day` | night ÷ midday power (solar-sensitive; *not* a model input) |
| `pf_loaded` | mean power factor when load > 0.8 kW |
| `night_run_mean_h`, `night_run_max_h`, `nights_with_1h_run_share` | length of continuous runs above 0.8 kW at night; share of nights with a run of 1 hour or more |
| `night_switch_on_per_night` | jumps of +0.6 to +2.5 kW per night (compressor-like start-ups) |
| `night_excess_kw`, `night_base_kw`, `evening_ramp_kw` | night power above the home's own baseline, the baseline itself, and evening minus daytime power |
| `solar_export_kwh_day`, `exports_solar` | solar export per day, and whether the home exports (not model inputs) |
| **`has_ac`** | **label:** owns at least one AC in survey wave 1 (empty if not surveyed) |
| `n_acs_w1`, `ac_inverter_any_w1` | number of ACs; whether any is an inverter AC |
| `has_solar`, `socio_economic_class`, `household_members` | survey context, used for subgroup analysis only |
| `labelled`, `split` | train / test (locked, stratified, hash-based) / unlabelled |
| `ac_status_changed_w1_w2` | AC ownership differs between survey waves 1 and 2 |

## Label quality
17.5% of labelled homes own an AC. Ownership is stable across survey waves (94.7% agreement, Cohen's κ = 0.80). 64 homes changed status between waves; excluding them was tested and gave no gain.

## Known limitations
- **LECO smart-meter homes only.** Compared with all surveyed homes, they are richer, more often have solar, and are clustered in certain areas. Many solar net-metering customers have smart meters.
- **Network-wide data outages** (Jan–early Mar 2024, and parts of June and Aug–Sept) reduce the data to about 160 complete days per meter.
- **The label is ownership, not use.** Owners who rarely use their AC look like homes without one.
- **Voltage is missing in 83% of readings** and is not used.
