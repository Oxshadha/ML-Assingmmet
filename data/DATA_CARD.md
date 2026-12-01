# Data Card: Sri Lankan Household Monthly Electricity Use (derived from RECON-SL)

## Source
- **Original dataset:** *Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)*. Authors: C. Algama, I. Fernando, M. Chandana, D. Dissanayake, N. Habaragamuwa, P. Ranage, J. Ramos and K. Amarasinghe (LIRNEasia et al.). Published on IEEE DataPort, 28 Feb 2025. DOI: [10.21227/n1dk-q860](https://dx.doi.org/10.21227/n1dk-q860)
- **Licence:** Creative Commons Attribution 4.0 (CC BY 4.0). This derived dataset is shared under the same licence, with attribution to the authors above.
- **Collection:** monthly billing data from the Lanka Electricity Company (LECO) for 4,063 households in the Western and Southern provinces (23 LECO customer service centre areas), linked to a face-to-face household survey (wave 1, Dec 2023 – Aug 2024).
- **Processing script:** [`src/data_prep.py`](../src/data_prep.py)

## What one row is
One row is **one household in one billing month** (January–October 2024).

| | |
|---|---|
| Records | 39,497 |
| Households | 4,024 |
| Columns | 34 (2 IDs, 31 features, 1 target) |
| File | `processed/recon_sl_household_month.csv` |

## Columns
| Column | Type | Description |
|---|---|---|
| `household_ID` | id | Anonymised household ID from RECON-SL |
| `billing_month` | id | Billing month (YYYY-MM) |
| `csc_area` | cat | LECO customer service centre area (location), 23 levels |
| `house_type` | cat | Single house with 1, 2 or 3+ floors / flat or apartment / other |
| `tenure` | cat | Owned / Rented / Rent-free |
| `socio_economic_class` | cat | Socio-economic class A (highest) to E |
| `built_period` | cat | Period the house was built |
| `water_heating` | cat | How bathing water is heated (none, electric geyser, solar, …) |
| `month` | int | Calendar month (1–12), to capture seasonality |
| `floor_area_sqft` | float | Floor area in sq ft (258 missing) |
| `household_members` | int | Number of people in the household |
| `children_under_15`, `elders_60_plus` | int | Age-group counts |
| `avg_hours_at_home_week` | float | Average hours a member spent at home in the last week |
| `monthly_expenditure_lkr` | float | Total household spending last month, LKR (1,329 missing) |
| `n_rooms` | int | Number of rooms |
| `n_acs`, `ac_hours_week` | int/float | Number of air conditioners and their total hours on per week |
| `n_fans`, `fan_hours_week` | int/float | Number of fans and their total hours on per week |
| `n_bulbs`, `lighting_kwh_week` | int/float | Number of bulbs and estimated lighting energy per week (wattage × hours) |
| `n_refrigerators`, `n_tvs`, `n_computers` | int | Appliance counts |
| `has_washing_machine`, `has_water_pump`, `has_electric_cooktop`, `has_microwave_or_oven`, `has_electric_kettle` | 0/1 | Owns the appliance |
| `uses_grid_for_cooking` | 0/1 | Cooks with grid electricity |
| `has_solar` | 0/1 | Has rooftop solar |
| `home_business` | 0/1 | Runs a business from the house |
| **`consumption_kwh`** | float | **Target:** units billed that month (kWh) |

## Cleaning steps
1. Kept billing months from 2024-01 to 2024-10, which overlap the survey period (40,630 rows).
2. Turned text values such as `"1,476"` into numbers, then dropped 288 rows with a missing target.
3. Dropped 845 rows with **0 kWh**. Notebook 01 showed these come from vacant houses or unread meters, not from solar net metering (χ² test).
4. **Extreme bills are kept.** Notebook 03 tested five outlier rules, and none improved cross-validated accuracy significantly. Large users are real households.
5. Built the appliance, AC, fan, light and room features by adding up each household's survey roster rows. Bulbs with a missing or impossible wattage were given the median wattage for that bulb type.

## How the cleaning decisions were made
Every cleaning decision above is backed by an experiment or statistical test in `notebooks/01_data_understanding.ipynb` and `notebooks/03_preprocessing_experiments.ipynb`.

## Known limitations
- **Only covers the LECO area** (the Colombo outskirts, Kalutara, Galle and nearby). It does not represent the whole of Sri Lanka, including CEB areas, rural districts and estates.
- **Appliance and usage answers are self-reported** and describe a single week, while the target is a monthly bill.
- For **solar households** on net metering, the bill may show net units rather than total use.
- The **survey was taken once** (wave 1). Changes in appliances during 2024 are not reflected; waves 2 and 3 record them but are not used here.
- Billing months are not always exactly 30 days.
