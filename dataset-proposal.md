# Dataset Proposal — BUAN/ECON 381 Project

**Student:** Tiago Lizier  **Course:** BUAN/ECON 381, Dr. Levkoff

**Business question:** How profitable is it to buy a house near the ocean in San Diego and rent it to visitors? The income side depends on (1) the nightly price a home can charge and (2) how often bookings are canceled.

---

## Task 1 — Regression

**Prediction problem.** Predict a listing's **nightly price** from its size, location and beach-area status, in order to estimate the rental income of an oceanfront home before buying it.

| Item | Detail |
|---|---|
| Data | San Diego Airbnb listings (Inside Airbnb format). Source: https://insideairbnb.com/get-the-data/ — *snapshot date: [to add]* |
| Collection | Web snapshot of public Airbnb listing pages |
| Rows | 5,019 entire-home listings after cleaning (raw: 6,554) |
| Output | `Price` (US$ per night), numeric and continuous |
| Inputs (8) | Bathrooms, Bedrooms, Accommodates, Beds, Latitude, Longitude, Minimum_Nights (numeric); Beach (0/1) |
| Signal | Bathrooms vs Price: r = 0.714 (key input); Bedrooms r = 0.706 |
| Leakage check | Review count and review score removed: a newly bought house has no reviews when we predict its price |

**Model candidates.**
1. Polynomials of degree 1–4 in Bathrooms (optimal degree chosen by 5-fold CV)
2. Natural cubic regression spline in Bathrooms (3 interior knots at the quartiles by default)
3. Linear regression on all 8 inputs
4. k-nearest neighbors regression on the same 8 inputs (default k = 10, tuned over k = 1…40)

**Error metric:** RMSE in dollars per night.

---

## Task 2 — Classification

**Prediction problem.** Predict whether a booking will be **canceled** from facts known when it is made, in order to estimate how many booked nights a beach rental will actually earn.

| Item | Detail |
|---|---|
| Data | Antonio, de Almeida & Nunes (2019), "Hotel booking demand datasets," *Data in Brief* 22, 41–49, doi:10.1016/j.dib.2018.11.126 |
| Collection | Property-management system records of a resort hotel and a city hotel in Portugal; bookings arriving 1 Jul 2015 – 31 Aug 2017 |
| Rows | Resort hotel only (closest to a beach rental): 32,832 clean bookings, random sample of 2,000 (seed 381) for live browser computation |
| Output | `is_canceled` (0/1); canceled = 23.5% of rows (above the 20% minimum) |
| Inputs (9) | lead_time, adr, nights, total_of_special_requests, previous_cancellations, adults (numeric); domestic, online_ta, is_repeated_guest (0/1) |
| Leakage check | Removed reservation_status, reservation_status_date (outcome itself), assigned_room_type, booking_changes, days_in_waiting_list (known only after booking) |
| Note | Different source and different output from Task 1, so the binary output is not a cut of the regression output |

**Model candidates.** M1 linear probability model, M2 logit, M3 probit (all on the same signal of 9 inputs), M4 k-nearest neighbors (default k = 15, tuned over odd k = 1…51).

**Error measures:** accuracy at the 50% threshold and AUC, cross-validated and on the holdout.

---

**Why these data:** Both datasets come from real business records with documented sources. Neither is a standard teaching dataset (Titanic, iris, mtcars, Boston housing). *I need to confirm that neither file is in the class repository or used in a class lab; see note to instructor.*
