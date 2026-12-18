# Is an Oceanfront Rental Worth It? Choosing the Best Predictive Model

BUAN/ECON 381 project (Dr. Levkoff) — Tiago Lizier

An interactive, single-file HTML activity that teaches how to select a predictive model, using two business problems behind one question: *how profitable is it to buy a house near the ocean in San Diego and rent it out?*

- **Regression:** predict an Airbnb home's nightly price (5,019 San Diego entire-home listings). Candidates: polynomials of degree 1–4, a natural cubic spline, a linear multivariate model, and k-nearest neighbors.
- **Classification:** predict whether a booking will be canceled (2,000 resort-hotel bookings). Candidates: linear probability model, logit, probit, and k-nearest neighbors.

Live page: `https://[username].github.io/buan381-project/`  ← replace after Step 7

## Files

```
buan381-project/
  index.html            the interactive activity (open by double-clicking; works offline)
  README.md             this file
  codebook.md           data sources and every cleaning step
  dataset-proposal.md   the one-page dataset proposal
  prompt-log.md         the AI prompts that produced the page
  data/raw/             untouched raw files
  data/clean/           cleaned data used by the page and the scripts
  data/partition_*.csv  training/holdout split and folds at seed 381 (exported from the page)
  data/page_values_seed381.csv   every number the page computes at the default settings
  scripts/clean_data.py      raw -> clean
  scripts/replication.py     Python replication
  scripts/replication.R      R replication
  scripts/python_check.csv, scripts/r_check.csv   last comparison output
```

## How to run the replication scripts

From the project folder:

```bash
python scripts/clean_data.py      # optional: rebuilds data/clean/ from data/raw/
python scripts/replication.py     # needs numpy, pandas, scipy, statsmodels  (about 1 minute)
Rscript scripts/replication.R     # base R + splines only                    (about 2 minutes)
```

Each script prints a table with its value, the page's value and the difference, and flags any difference beyond three significant digits.

**Last run:** Python 270/270 values match; R 270/270 values match (largest differences are around 1e-8). R fits the spline with its own `splines::ns()` basis as an independent check. Logit and probit are checked against `statsmodels` and `glm()`.

## Acceptance tests (default settings: seed 381, 70% training, K = 5)

| Test | Result |
|---|---|
| 1. Opens offline with no console errors | Pass (tested in Chrome with the network switched off) |
| 2. Same seed gives the same partition and tables on reload | Pass |
| 3. Page matches the replication scripts to 3 significant digits | Pass (270 of 270 values) |
| 4. At λ = 0 each regularized model reproduces its unregularized coefficients | Pass (difference 0 for all 10 penalized models) |
| 5. R and Python scripts agree | Pass |
| 6. Numbers quoted in the text match the page | Pass: the text's numbers are filled in from the live results |

To check a different seed: change the seed on the page, click **Page values (current settings)** and the two partition buttons at the bottom of the page, replace the three files in `data/`, and run the scripts. (Set `K_SPLINE`, `K_REG` and `K_CLS` at the top of each script if you changed those controls.)

## Data sources
- Airbnb: San Diego listings in the Inside Airbnb format, https://insideairbnb.com/get-the-data/ (snapshot date: see codebook).
- Hotels: Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126 (CC BY 4.0).
