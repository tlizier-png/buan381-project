# AI Prompt Log

AI assistant used: Claude (claude.ai), December 17, 2026.

The course asks for the prompts that produced the final page. This project was built in one conversation. Below are my prompts in order, with what each one produced.

| # | My prompt (summary or quote) | What it produced |
|---|---|---|
| 1 | Asked Claude to act as an interactive data analytics project mentor and take me through a 6-phase project (inspection, cleaning, EDA, modeling, validation, deliverable), one phase at a time. | Plan for the six phases; asked for the data. |
| 2 | Shared the project instructions (BUAN-ECON 381 Project Instructions .html). | Asked me to upload the file (it was a local link). |
| 3 | Uploaded `Regression-SDAirBnB.csv` and `Classification-hotels.csv`. Business question: "How profitable is it to buy and rent a house in front of the ocean?" | First inspection of both files: rows, columns, missing values, Price outliers, location dummies. |
| 4 | Uploaded the instructions file and asked: "analyze everything, adjust and fix so that everything sets accordingly." | Mapped the phases to the course Steps 1–7. Flagged: possible class-repository data, leakage in `reservation_status`, the hotel file being too large for the browser, extreme Airbnb prices, and the Portugal-vs-San Diego gap. |
| 5 | "Please complete the whole activity and solve all the fixes." | Cleaning script and codebook; JavaScript model engine; the 10-Part `index.html`; R and Python replication scripts; acceptance tests; this log. |

## Key decisions made during the build (and why)
- **Regression rows:** entire homes only (the business question is buying a house); prices above $1,000 removed (placeholder values like $24,999); review variables removed as leakage (a new purchase has no reviews).
- **Classification rows:** resort hotel only; leakage variables removed; parking removed (perfect separation); a seeded sample of 2,000 rows so the page can re-estimate every model live.
- **Key input:** Bathrooms (r = 0.714 with Price, highest in absolute value). Because Bathrooms takes few values, duplicate spline knots are merged, and the page says so.
- **Regression metric:** RMSE in dollars.
- **Model of my choice / M4:** k-nearest neighbors for both tasks (easy to verify exactly in R and Python).
- **Bug caught by the replication check:** the first version of the normal cdf in the page was inaccurate, so the probit model stopped before converging. A new normal cdf fixed it; the probit now converges in 7 Newton iterations and matches `statsmodels` and R `glm()`.

## Note
The course asks that I write the explanatory text and the Part 9 closing myself and use Prompt 9 to check them. The text in this version was drafted by Claude at my request. **Before submitting, I will rewrite it in my own words** and then re-check that every number I quote matches the page (Prompt 9). Any further prompts I use will be added below.

| # | Later prompt | What it produced |
|---|---|---|
| 6 | | |
