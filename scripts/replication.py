"""
BUAN/ECON 381 project - Python replication script.

Reproduces every coefficient and every error shown in the interactive page at the
default settings (seed 381, 70% training, K = 5, 3 spline knots, k = 10 / k = 15),
then prints a table that compares each value with the value the page computes.

Run from the project folder:   python scripts/replication.py
Needs: numpy, pandas, scipy, statsmodels
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, rankdata

# ------------------------------------------------------------------
# 0. Data, partitions (exported from the page) and the page's own values
# ------------------------------------------------------------------
air = pd.read_csv("data/clean/airbnb_clean.csv")
hot = pd.read_csv("data/clean/hotels_clean.csv")
part_air = pd.read_csv("data/partition_airbnb_seed381.csv")
part_hot = pd.read_csv("data/partition_hotels_seed381.csv")
page = pd.read_csv("data/page_values_seed381.csv").set_index("name")["value"]

REG_Y, REG_KEY = "Price", "Bathrooms"
REG_INPUTS = ["Bathrooms", "Bedrooms", "Accommodates", "Beds", "Beach", "Latitude", "Longitude", "Minimum_Nights"]
CLS_Y = "is_canceled"
CLS_INPUTS = ["lead_time", "adr", "nights", "total_of_special_requests", "previous_cancellations",
              "adults", "domestic", "online_ta", "is_repeated_guest"]
K_SPLINE, K_REG, K_CLS = 3, 10, 15


def split(part):
    """Training rows, holdout rows (0-based) and the K folds, exactly as the page dealt them."""
    tr = np.where(part["partition"] == "train")[0]
    ho = np.where(part["partition"] == "holdout")[0]
    fold = part["fold"].to_numpy()
    folds = []
    for k in sorted(np.unique(fold[tr]).astype(int)):
        te = tr[fold[tr] == k]
        folds.append((tr[fold[tr] != k], te))
    return tr, ho, folds


# ------------------------------------------------------------------
# 1. Features. Every fit standardizes with the rows it is fit on (ddof = 1).
# ------------------------------------------------------------------
def standardizer(F_fit):
    mu, sd = F_fit.mean(axis=0), F_fit.std(axis=0, ddof=1)
    return lambda F: (F - mu) / sd


def quantile7(x, p):
    return np.quantile(x, p)  # numpy default = R type 7


def spline_knots(x_fit, q):
    lo, hi = x_fit.min(), x_fit.max()
    req = [quantile7(x_fit, i / (q + 1)) for i in range(1, q + 1)]
    inner = sorted({v for v in req if lo < v < hi})
    return [lo] + inner + [hi]


def spline_basis(x, k):
    """Natural cubic spline basis (Hastie, Tibshirani & Friedman, ESL eq. 5.4-5.5), no constant."""
    K = len(k)
    c3 = lambda v: np.where(v > 0, v ** 3, 0.0)
    d = lambda j: (c3(x - k[j]) - c3(x - k[K - 1])) / (k[K - 1] - k[j])
    cols = [x] + [d(j) - d(K - 2) for j in range(K - 2)]
    return np.column_stack(cols)


def builder(spec, df, rows, task):
    """Returns a function rows -> standardized design matrix (no constant), fitted on `rows`."""
    if task == "reg" and spec["type"] == "poly":
        x = df[REG_KEY].to_numpy(float)
        m, s = x[rows].mean(), x[rows].std(ddof=1)
        raw = lambda r: np.column_stack([((x[r] - m) / s) ** p for p in range(1, spec["d"] + 1)])
    elif task == "reg" and spec["type"] == "spline":
        x = df[REG_KEY].to_numpy(float)
        kn = spline_knots(x[rows], spec["knots"])
        raw = lambda r: spline_basis(x[r], kn)
    else:
        cols = REG_INPUTS if task == "reg" else CLS_INPUTS
        A = df[cols].to_numpy(float)
        raw = lambda r: A[r]
    st = standardizer(raw(rows))
    return lambda r: st(raw(r))


# ------------------------------------------------------------------
# 2. Estimators
# ------------------------------------------------------------------
def loss_parts(fam, y, eta):
    """Loss, first derivative and curvature of the per-row loss with respect to the signal eta."""
    if fam == "gauss":
        e = y - eta
        return e ** 2, -2 * e, np.full_like(eta, 2.0)
    if fam == "logit":
        p = 1 / (1 + np.exp(-eta))
        loss = np.logaddexp(0, eta) - y * eta
        return loss, p - y, np.maximum(p * (1 - p), 1e-12)
    P, Q, ph = norm.cdf(eta), norm.sf(eta), norm.pdf(eta)
    l1, l0 = ph / P, ph / Q
    loss = np.where(y == 1, -norm.logcdf(eta), -norm.logsf(eta))
    d1 = np.where(y == 1, -l1, l0)
    w = np.where(y == 1, l1 * (eta + l1), l0 * (l0 - eta))
    return loss, d1, np.maximum(w, 1e-12)


def objective(fam, X, y, b, pen, lam):
    eta = b[0] + X @ b[1:]
    pen_val = lam * np.sum(b[1:] ** 2) if pen == "ridge" else lam * np.sum(np.abs(b[1:])) if pen == "lasso" else 0
    return loss_parts(fam, y, eta)[0].mean() + pen_val


def fit_penalized(fam, X, y, pen, lam):
    """Minimize mean loss + penalty. Ridge: Newton steps. Lasso: proximal Newton with coordinate descent."""
    n, p = X.shape[0], X.shape[1] + 1
    Z = np.column_stack([np.ones(n), X])
    b = np.zeros(p)
    b[0] = y.mean() if fam == "gauss" else 0.0
    obj = objective(fam, X, y, b, pen, lam)
    for _ in range(200):
        _, d1, w = loss_parts(fam, y, Z @ b)
        g = Z.T @ d1 / n
        H = (Z * w[:, None]).T @ Z / n
        if pen == "ridge":
            A = H.copy(); A[1:, 1:] += 2 * lam * np.eye(p - 1)
            rhs = -g.copy(); rhs[1:] -= 2 * lam * b[1:]
            theta = b + np.linalg.solve(A, rhs)
        else:  # lasso
            theta = b.copy()
            for _ in range(100000):
                maxch = 0.0
                for c in range(p):
                    r = H[c, c] * b[c] - g[c] - (H[c] @ (theta - b) - H[c, c] * (theta[c] - b[c]))
                    if c == 0:
                        nv = r / H[c, c]
                    else:
                        nv = np.sign(r) * max(abs(r) - lam, 0.0) / H[c, c]
                    maxch = max(maxch, abs(nv - theta[c])); theta[c] = nv
                if maxch < 1e-13:
                    break
        step = 1.0
        for _ in range(40):
            cand = b + step * (theta - b)
            cobj = objective(fam, X, y, cand, pen, lam)
            if cobj <= obj + 1e-15:
                break
            step /= 2
        change = np.max(np.abs(cand - b)); b, obj = cand, cobj
        if change < 1e-10:
            break
    return b


def fit_unpenalized(fam, X, y):
    """Library estimators, as an independent check on the page's own solver."""
    Z = sm.add_constant(X, has_constant="add")
    if fam == "gauss":
        return np.linalg.lstsq(Z, y, rcond=None)[0]
    model = sm.Logit(y, Z) if fam == "logit" else sm.Probit(y, Z)
    return model.fit(method="newton", tol=1e-12, maxiter=200, disp=0).params


def knn_predict(Xtr, ytr, Xq, k):
    """Mean output of the k nearest training rows; ties broken by training row order."""
    out = np.empty(len(Xq))
    for s in range(0, len(Xq), 250):
        D = ((Xq[s:s + 250, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)
        nn = np.argsort(D, axis=1, kind="stable")[:, :k]
        out[s:s + 250] = ytr[nn].mean(axis=1)
    return out


def fit_predict(spec, df, task, fit_rows, pred_rows_list):
    """Fit on fit_rows; return (coefficients or None, [predictions for each set of rows])."""
    B = builder(spec, df, fit_rows, task)
    ycol = REG_Y if task == "reg" else CLS_Y
    y = df[ycol].to_numpy(float)
    Xf, yf = B(fit_rows), y[fit_rows]
    if spec["type"] == "knn":
        return None, [knn_predict(Xf, yf, B(r), spec["k"]) for r in pred_rows_list]
    fam = "gauss" if (task == "reg" or spec["type"] == "lpm") else spec["type"]
    pen, lam = spec.get("pen", "none"), spec.get("lam", 0.0)
    if pen == "none" or lam == 0:
        b = fit_unpenalized(fam, Xf, yf)
    elif fam == "gauss" and pen == "ridge":  # closed form
        n = len(yf); Z = np.column_stack([np.ones(n), Xf]); A = Z.T @ Z / n
        A[1:, 1:] += lam * np.eye(Z.shape[1] - 1); b = np.linalg.solve(A, Z.T @ yf / n)
    else:
        b = fit_penalized(fam, Xf, yf, pen, lam)
    preds = []
    for r in pred_rows_list:
        eta = b[0] + B(r) @ b[1:]
        preds.append(1 / (1 + np.exp(-eta)) if fam == "logit" else norm.cdf(eta) if fam == "probit" else eta)
    return b, preds


# ------------------------------------------------------------------
# 3. Error measures
# ------------------------------------------------------------------
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mse(y, p): return float(np.mean((y - p) ** 2))
def acc(y, p, t=0.5): return float(np.mean((p >= t).astype(int) == y))


def auc(y, s):
    r = rankdata(s)  # average ranks for ties
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate(spec, df, task, tr, ho, folds):
    y = df[REG_Y if task == "reg" else CLS_Y].to_numpy(float)
    b, (p_in, p_ho) = fit_predict(spec, df, task, tr, [tr, ho])
    out = {"beta": b, "p_in": p_in, "p_ho": p_ho}
    fold_vals = []
    for ftr, fte in folds:
        _, (pf,) = fit_predict(spec, df, task, ftr, [fte])
        fold_vals.append(mse(y[fte], pf) if task == "reg" else (acc(y[fte], pf), auc(y[fte], pf)))
    if task == "reg":
        out.update(inErr=rmse(y[tr], p_in), cvErr=float(np.sqrt(np.mean(fold_vals))), holdErr=rmse(y[ho], p_ho))
    else:
        out.update(inAcc=acc(y[tr], p_in), inAuc=auc(y[tr], p_in), cvAcc=float(np.mean([v[0] for v in fold_vals])),
                   cvAuc=float(np.mean([v[1] for v in fold_vals])), holdAcc=acc(y[ho], p_ho), holdAuc=auc(y[ho], p_ho))
    return out


# ------------------------------------------------------------------
# 4. Lambda grids and tuning (same folds as the benchmark)
# ------------------------------------------------------------------
def grid(lo, hi, n=25): return [0.0] + [10 ** (lo + (hi - lo) * i / (n - 1)) for i in range(n)]


def lambda_grid(spec, df, task, rows, pen):
    if pen == "lasso":
        fam = "gauss" if (task == "reg" or spec["type"] == "lpm") else spec["type"]
        B = builder(spec, df, rows, task)
        X = B(rows); y = df[REG_Y if task == "reg" else CLS_Y].to_numpy(float)[rows]
        b0 = y.mean() if fam == "gauss" else (np.log(y.mean() / (1 - y.mean())) if fam == "logit" else norm.ppf(y.mean()))
        _, d1, _ = loss_parts(fam, y, np.full(len(y), b0))
        lmax = np.max(np.abs(X.T @ d1 / len(y)))
        return grid(np.log10(lmax) - 4, np.log10(lmax))
    return grid(-3, 2) if (task == "reg") else grid(-4, 1)


def tune_lambda(spec, df, task, tr, ho, folds, pen):
    rows = []
    for lam in lambda_grid(spec, df, task, tr, pen):
        r = evaluate(dict(spec, pen=pen, lam=lam), df, task, tr, ho, folds)
        rows.append((lam, r))
    key = (lambda r: r["cvErr"]) if task == "reg" else (lambda r: -r["cvAcc"])
    best = 0
    for i, (_, r) in enumerate(rows):  # ties -> larger lambda
        if key(r) <= key(rows[best][1]):
            best = i
    return rows[0][1], rows[best]


# ------------------------------------------------------------------
# 5. Run everything and collect values with the page's names
# ------------------------------------------------------------------
vals = {}
tr, ho, folds = split(part_air)
vals["reg_n_train"], vals["reg_n_hold"] = len(tr), len(ho)
reg_specs = [("Degree_%d" % d, {"type": "poly", "d": d}) for d in (1, 2, 3, 4)] + [
    ("Spline", {"type": "spline", "knots": K_SPLINE}), ("Multivariate_linear", {"type": "linear"}),
    ("Multivariate_kNN", {"type": "knn", "k": K_REG})]
bench = {}
for nm, sp in reg_specs:
    r = evaluate(sp, air, "reg", tr, ho, folds); bench[nm] = r
    if r["beta"] is not None:
        for i, b in enumerate(r["beta"]): vals[f"reg_{nm}_beta{i}"] = b
    vals[f"reg_{nm}_in_rmse"], vals[f"reg_{nm}_cv_rmse"], vals[f"reg_{nm}_hold_rmse"] = r["inErr"], r["cvErr"], r["holdErr"]
for i, k in enumerate(spline_knots(air[REG_KEY].to_numpy(float)[tr], K_SPLINE)): vals[f"reg_spline_knot{i}"] = k
cv_deg = [bench["Degree_%d" % d]["cvErr"] for d in (1, 2, 3, 4)]
opt = int(np.argmin(cv_deg)) + 1
vals["reg_optimal_degree"] = opt

for pen in ("ridge", "lasso"):
    for nm, sp, base in [("poly", {"type": "poly", "d": opt}, "Degree_%d" % opt), ("linear", {"type": "linear"}, "Multivariate_linear")]:
        r0, (lam, rb) = tune_lambda(sp, air, "reg", tr, ho, folds, pen)
        vals[f"regtune_{nm}_{pen}_value"] = lam
        vals[f"regtune_{nm}_{pen}_hold_before"], vals[f"regtune_{nm}_{pen}_hold_after"] = bench[base]["holdErr"], rb["holdErr"]
        for i, b in enumerate(rb["beta"]): vals[f"regtune_{nm}_{pen}_beta{i}"] = b
# spline knots 1..5 (ties -> fewer knots)
sres = [evaluate({"type": "spline", "knots": q}, air, "reg", tr, ho, folds) for q in range(1, 6)]
qb = int(np.argmin([r["cvErr"] for r in sres]))
vals["regtune_spline_tune_value"] = qb + 1
vals["regtune_spline_tune_hold_before"], vals["regtune_spline_tune_hold_after"] = bench["Spline"]["holdErr"], sres[qb]["holdErr"]
# kNN k = 1..40 (ties -> larger k)
kres = [(k, evaluate({"type": "knn", "k": k}, air, "reg", tr, ho, folds)) for k in range(1, 41)]
kb = 0
for i, (k, r) in enumerate(kres):
    if r["cvErr"] <= kres[kb][1]["cvErr"]: kb = i
vals["regtune_knn_tune_value"] = kres[kb][0]
vals["regtune_knn_tune_hold_before"], vals["regtune_knn_tune_hold_after"] = bench["Multivariate_kNN"]["holdErr"], kres[kb][1]["holdErr"]

# ---------------- classification ----------------
tr, ho, folds = split(part_hot)
y_ho = hot[CLS_Y].to_numpy(int)[ho]
vals["cls_n_train"], vals["cls_n_hold"] = len(tr), len(ho)
cb = {}
for nm, sp in [("lpm", {"type": "lpm"}), ("logit", {"type": "logit"}), ("probit", {"type": "probit"}), ("knn", {"type": "knn", "k": K_CLS})]:
    r = evaluate(sp, hot, "cls", tr, ho, folds); cb[nm] = r
    if r["beta"] is not None:
        for i, b in enumerate(r["beta"]): vals[f"cls_{nm}_beta{i}"] = b
    for k in ("inAcc", "cvAcc", "holdAcc", "inAuc", "cvAuc", "holdAuc"): vals[f"cls_{nm}_{k}"] = r[k]
    h = (r["p_ho"] >= 0.5).astype(int)
    vals[f"cls_{nm}_hold_tn"] = int(((h == 0) & (y_ho == 0)).sum()); vals[f"cls_{nm}_hold_fp"] = int(((h == 1) & (y_ho == 0)).sum())
    vals[f"cls_{nm}_hold_fn"] = int(((h == 0) & (y_ho == 1)).sum()); vals[f"cls_{nm}_hold_tp"] = int(((h == 1) & (y_ho == 1)).sum())
vals["cls_lpm_out_of_range_train"] = int(((cb["lpm"]["p_in"] < 0) | (cb["lpm"]["p_in"] > 1)).sum())
vals["cls_lpm_out_of_range_hold"] = int(((cb["lpm"]["p_ho"] < 0) | (cb["lpm"]["p_ho"] > 1)).sum())
for nm in ("lpm", "logit", "probit"):
    for pen in ("ridge", "lasso"):
        r0, (lam, rb) = tune_lambda({"type": nm}, hot, "cls", tr, ho, folds, pen)
        p = f"clstune_{nm}_{pen}"
        vals[p + "_value"] = lam
        vals[p + "_hold_acc_before"], vals[p + "_hold_acc_after"] = cb[nm]["holdAcc"], rb["holdAcc"]
        vals[p + "_hold_auc_before"], vals[p + "_hold_auc_after"] = cb[nm]["holdAuc"], rb["holdAuc"]
        for i, b in enumerate(rb["beta"]): vals[f"{p}_beta{i}"] = b
kres = [(k, evaluate({"type": "knn", "k": k}, hot, "cls", tr, ho, folds)) for k in range(1, 52, 2)]
kb = 0
for i, (k, r) in enumerate(kres):
    if r["cvAcc"] >= kres[kb][1]["cvAcc"]: kb = i
vals["clstune_knn_tune_value"] = kres[kb][0]
vals["clstune_knn_tune_hold_acc_before"], vals["clstune_knn_tune_hold_acc_after"] = cb["knn"]["holdAcc"], kres[kb][1]["holdAcc"]
vals["clstune_knn_tune_hold_auc_before"], vals["clstune_knn_tune_hold_auc_after"] = cb["knn"]["holdAuc"], kres[kb][1]["holdAuc"]

# ------------------------------------------------------------------
# 6. Compare with the page (flag anything that differs beyond 3 significant digits)
# ------------------------------------------------------------------
rows, bad = [], 0
for name, pv in page.items():
    sv = vals.get(name, np.nan)
    diff = sv - pv
    ok = abs(diff) <= 5e-4 * abs(pv) or abs(diff) < 1e-8
    bad += (not ok)
    rows.append((name, sv, pv, diff, "" if ok else "  <-- CHECK"))
missing = [k for k in vals if k not in page.index]
out = pd.DataFrame(rows, columns=["value", "script", "page", "difference", "flag"])
pd.set_option("display.max_rows", 500); pd.set_option("display.width", 140)
print(out.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
print(f"\n{len(rows)} values compared; {bad} differ beyond three significant digits; {len(missing)} script values not on the page.")
out.to_csv("scripts/python_check.csv", index=False)
