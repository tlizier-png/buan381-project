# Codebook — BUAN/ECON 381 Project

Every cleaning step is done by `scripts/clean_data.py`, which reads the untouched raw files in `data/raw/` and writes the cleaned files in `data/clean/`. Run it from the project folder: `python scripts/clean_data.py`.

---

## 1. Regression dataset — San Diego Airbnb listings

| Item | Detail |
|---|---|
| Raw file | `data/raw/Regression-SDAirBnB.csv` (6,554 rows × 23 columns), kept untouched |
| Cleaned file | `data/clean/airbnb_clean.csv` (5,019 rows × 11 columns incl. `row_id`) |
| Source | San Diego Airbnb listing data in the Inside Airbnb format. Inside Airbnb collects public listing pages: https://insideairbnb.com/get-the-data/ |
| Collection method | Web snapshot of public Airbnb listing pages (Inside Airbnb). Region dummies (South_Beach, North_Beach, Central_City, North_Valley, East_of_805, Beach, No_Beach) and room-type dummies were already added in the file I received. |
| Date collected | **TO DO: add the snapshot date and the exact download link of the source file.** |
| One row | One Airbnb listing |
| Output | `Price`: nightly price in US dollars |

### Cleaning steps (rows after each step)

| Step | What was done | Why | Rows |
|---|---|---|---|
| — | Raw file | | 6,554 |
| R1 | Dropped exact duplicate rows | Same listing counted twice | 6,552 |
| R2 | Kept `Room_Type == "Entire home/apt"` only | The business question is buying a whole house to rent; private rooms, shared rooms and hotel rooms are a different product | 5,166 |
| R3 | Dropped rows with `Beach = 0` and `No_Beach = 0` | No region assigned (data error) | 5,164 |
| R4 | Dropped `Price > 1000` | Placeholder and extreme values (maximum was $24,999) that would dominate a squared-error metric | 5,081 |
| R5 | Dropped `Minimum_Nights > 30` | Monthly rentals are a different market from short stays | 5,023 |
| R6 | Dropped `Bathrooms == 0` | An entire home with no bathroom is a data-entry error | 5,019 |
| R7 | Kept 10 columns, added `row_id` (1…5,019) | See variable list below | 5,019 |

### Variables removed on purpose
- `Number_of_Reviews`, `Review_Score_Rating`: **not known at the time of prediction.** A house an investor is about to buy has no reviews yet. Using them would be leakage for this business question.
- `Room_Type`, `House_Apartment`, `Private_Room`, `Shared_Room`: constant after step R2.
- `South_Beach`, `North_Beach`, `Central_City`, `North_Valley`, `East_of_805`, `No_Beach`: the region is represented by `Beach` plus `Latitude`/`Longitude`. Keeping all region dummies would duplicate the location information.
- `Maximum_Nights`: not related to price (r ≈ 0.01) and mostly the platform default.

### Variables kept

| Variable | Type | Units | Definition | Role |
|---|---|---|---|---|
| `Price` | numeric | US$ per night | Nightly price | Output |
| `Bathrooms` | numeric | bathrooms (half steps) | Number of bathrooms | Input; **key input** (highest |r| with Price, 0.714) |
| `Bedrooms` | numeric | bedrooms | Number of bedrooms | Input |
| `Accommodates` | numeric | guests | Maximum guests | Input |
| `Beds` | numeric | beds | Number of beds | Input |
| `Beach` | categorical (0/1) | indicator | 1 = beach-area region (North or South Beach) | Input (enters as one indicator) |
| `Latitude` | numeric | degrees | Latitude | Input |
| `Longitude` | numeric | degrees | Longitude | Input |
| `Minimum_Nights` | numeric | nights | Minimum stay | Input |
| `Neighbourhood` | categorical | name | Neighbourhood name | Description only (not a model input) |

Note on the spline: `Bathrooms` takes few distinct values (51% of homes have exactly 1). When two quantile knots land on the same value they are merged, and the page reports how many distinct knots were used.

---

## 2. Classification dataset — Resort hotel bookings

| Item | Detail |
|---|---|
| Raw file | `data/raw/Classification-hotels.csv` (119,390 rows × 32 columns), kept untouched |
| Cleaned file | `data/clean/hotels_clean.csv` (2,000 rows × 11 columns incl. `row_id`) |
| Source | Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126 (open access, CC BY 4.0) |
| Collection method | Extracted by the authors from the property-management systems of two hotels in Portugal (H1 = resort hotel, H2 = city hotel); hotel and customer identifiers removed |
| Date collected | Bookings due to arrive between 1 July 2015 and 31 August 2017 |
| One row | One hotel booking |
| Output | `is_canceled`: 1 = canceled, 0 = not canceled |

### Cleaning steps (rows after each step)

| Step | What was done | Why | Rows |
|---|---|---|---|
| — | Raw file | | 119,390 |
| C1 | Kept `hotel == "Resort Hotel"` | Closest match to a beach vacation rental | 40,060 |
| C2 | Dropped exact duplicate rows | Duplicated records | 33,968 |
| C3 | Dropped `adr <= 0` | Complimentary stays or errors; not a real booking price | 33,266 |
| C4 | Dropped rows with missing `country` or `children` | Missing values (488 / 4 in the full file) | 32,833 |
| C5 | Dropped `adults == 0` | Not a real stay | 32,832 |
| C6 | Created `nights` = `stays_in_weekend_nights` + `stays_in_week_nights`; `domestic` = 1 if `country == "PRT"`; `online_ta` = 1 if `market_segment == "Online TA"` | Inputs known when the booking is made | 32,832 |
| C7 | Random sample of 2,000 rows (`pandas.DataFrame.sample(n=2000, random_state=381)`) | Every model must be re-estimated live in the browser; 32,832 rows would freeze the page | 2,000 |
| C8 | Kept 10 columns, added `row_id` (1…2,000) | See variable list below | 2,000 |

Class balance after cleaning: 470 canceled (23.5%), 1,530 not canceled (76.5%). The less common class is above the 20% minimum.

### Variables removed on purpose (leakage and other reasons)
- **Leakage:** `reservation_status` (Canceled / No-Show / Check-Out is the outcome itself; it matches `is_canceled` exactly) and `reservation_status_date` (set when the booking ends).
- **Known only after booking:** `assigned_room_type`, `booking_changes`, `days_in_waiting_list`.
- `required_car_parking_spaces`: no booking with a parking space was ever canceled (0 of 5,252 in the resort data). That is perfect separation, which pushes logit and probit coefficients to infinity, so the models could not converge.
- `agent`, `company`: ID codes with many missing values (company missing for 94% of rows).
- `arrival_date_*`, `meal`, `distribution_channel`, `reserved_room_type`, `customer_type`, `deposit_type`, `babies`, `children`: left out to keep a compact set of inputs that run fast in the browser. (`deposit_type = Non Refund` is only 0.6% of resort bookings.)
- `hotel`: constant after step C1. `country`: replaced by the `domestic` indicator.

### Variables kept

| Variable | Type | Units | Definition |
|---|---|---|---|
| `is_canceled` | categorical (0/1) | indicator | Output: 1 = canceled |
| `lead_time` | numeric | days | Days between booking and arrival |
| `adr` | numeric | € per night | Average daily rate |
| `nights` | numeric | nights | Length of stay |
| `total_of_special_requests` | numeric | requests | Number of special requests |
| `previous_cancellations` | numeric | bookings | Earlier bookings the customer canceled |
| `adults` | numeric | people | Number of adults |
| `domestic` | categorical (0/1) | indicator | 1 = guest from Portugal |
| `online_ta` | categorical (0/1) | indicator | 1 = booked through an online travel agent |
| `is_repeated_guest` | categorical (0/1) | indicator | 1 = has stayed before |

Count variables (`adults`, `previous_cancellations`) enter as numbers. The three 0/1 variables enter as one indicator each.

---

## 3. Files produced by the page (used by the replication scripts)

| File | What it is |
|---|---|
| `data/partition_airbnb_seed381.csv` | For each Airbnb row: `train`/`holdout` and fold number (seed 381, 70% training, K = 5). Also downloadable from the page. |
| `data/partition_hotels_seed381.csv` | The same for the hotel rows |
| `data/page_values_seed381.csv` | Every coefficient and error the page computes at the default settings (270 values) |

---

## 4. Model and estimation details (so the scripts can match the page)

- Random numbers: mulberry32 seeded generator; Fisher–Yates shuffle to partition, then a second shuffle of the training rows to deal them into K folds.
- Standardization: every fit uses the mean and standard deviation (n − 1) of the rows it is fit on.
- Polynomials: z = standardized Bathrooms; features z, z², …, z^d, each standardized again.
- Spline: natural cubic regression spline, basis from Hastie, Tibshirani & Friedman (ESL) eq. 5.4–5.5. Boundary knots = training min and max; interior knots = type-7 quantiles at i/(q+1), duplicates and values on the boundary removed.
- Linear models, LPM, logit and probit: Newton's method (exact Hessian), stopping when the largest coefficient change < 1e-10. Ridge adds λΣβⱼ²; lasso adds λΣ|βⱼ| (proximal Newton with coordinate descent). The intercept is not penalized. Cost: mean squared error (regression, LPM) or mean negative log-likelihood (logit, probit).
- λ grids: λ = 0 plus 25 log-spaced values. Ridge: 10⁻³ to 10² (price), 10⁻⁴ to 10¹ (classification). Lasso: λmax·10⁻⁴ to λmax, where λmax is the smallest λ that sets every coefficient to 0. Ties go to the larger λ.
- kNN: Euclidean distance on standardized inputs; ties broken by training row order. Regression: mean of neighbours' prices (k = 1…40). Classification: share of canceled neighbours, predict 1 if ≥ 0.5 (k = 1, 3, …, 51).
- CV RMSE = √(mean of the K fold MSEs). CV accuracy and CV AUC = mean over folds. AUC = Mann–Whitney statistic with average ranks for ties.
