# =====================================================================
# BUAN/ECON 381 project - R replication script
#
# Reproduces every coefficient and every error shown in the interactive page at
# the default settings (seed 381, 70% training, K = 5, 3 spline knots,
# k = 10 for regression kNN, k = 15 for classification kNN), then prints a
# table comparing each value with the page's value.
#
# Run from the project folder:   Rscript scripts/replication.R
# Uses base R and the 'splines' package (ships with R). No other packages.
# =====================================================================
library(splines)

air <- read.csv("data/clean/airbnb_clean.csv")
hot <- read.csv("data/clean/hotels_clean.csv")
part_air <- read.csv("data/partition_airbnb_seed381.csv")
part_hot <- read.csv("data/partition_hotels_seed381.csv")
page <- read.csv("data/page_values_seed381.csv")

REG_Y <- "Price"; REG_KEY <- "Bathrooms"
REG_INPUTS <- c("Bathrooms", "Bedrooms", "Accommodates", "Beds", "Beach", "Latitude", "Longitude", "Minimum_Nights")
CLS_Y <- "is_canceled"
CLS_INPUTS <- c("lead_time", "adr", "nights", "total_of_special_requests", "previous_cancellations",
                "adults", "domestic", "online_ta", "is_repeated_guest")
K_SPLINE <- 3; K_REG <- 10; K_CLS <- 15

# Training rows, holdout rows and folds exactly as the page dealt them (1-based rows)
split_rows <- function(part) {
  tr <- which(part$partition == "train"); ho <- which(part$partition == "holdout")
  ks <- sort(unique(part$fold[tr]))
  folds <- lapply(ks, function(k) list(train = tr[part$fold[tr] != k], test = tr[part$fold[tr] == k]))
  list(tr = tr, ho = ho, folds = folds)
}

# ---------------------------------------------------------------------
# 1. Features: every fit standardizes with the rows it is fit on (sd uses n - 1)
# ---------------------------------------------------------------------
standardizer <- function(Ffit) {
  mu <- colMeans(Ffit); s <- apply(Ffit, 2, sd)
  function(F) sweep(sweep(F, 2, mu, "-"), 2, s, "/")
}
spline_knots <- function(xfit, q) {
  lo <- min(xfit); hi <- max(xfit)
  req <- quantile(xfit, (1:q) / (q + 1), type = 7, names = FALSE)
  inner <- sort(unique(req[req > lo & req < hi]))
  list(inner = inner, lo = lo, hi = hi)
}
esl_basis <- function(x, k) {
  K <- length(k); c3 <- function(v) ifelse(v > 0, v^3, 0)
  d <- function(j) (c3(x - k[j]) - c3(x - k[K])) / (k[K] - k[j])
  cbind(x, sapply(seq_len(K - 2), function(j) d(j) - d(K - 1)))
}
builder <- function(spec, df, rows, task) {
  if (task == "reg" && spec$type == "poly") {
    x <- df[[REG_KEY]]; m <- mean(x[rows]); s <- sd(x[rows])
    raw <- function(r) { z <- (x[r] - m) / s; sapply(1:spec$d, function(p) z^p) }
  } else if (task == "reg" && spec$type == "spline") {
    x <- df[[REG_KEY]]; kn <- spline_knots(x[rows], spec$knots)
    if (isTRUE(spec$esl)) {
      # the page's basis (ESL eq. 5.4-5.5), used only to report the page's coefficients
      raw <- function(r) esl_basis(x[r], c(kn$lo, kn$inner, kn$hi))
    } else {
      # R's own natural cubic spline basis (independent of the page's basis; same fitted curve)
      raw <- function(r) ns(x[r], knots = kn$inner, Boundary.knots = c(kn$lo, kn$hi))
    }
  } else {
    cols <- if (task == "reg") REG_INPUTS else CLS_INPUTS
    A <- as.matrix(df[, cols]); raw <- function(r) A[r, , drop = FALSE]
  }
  st <- standardizer(as.matrix(raw(rows)))
  function(r) st(as.matrix(raw(r)))
}

# ---------------------------------------------------------------------
# 2. Estimators
# ---------------------------------------------------------------------
loss_parts <- function(fam, y, eta) {
  if (fam == "gauss") { e <- y - eta; return(list(loss = e^2, d1 = -2 * e, w = rep(2, length(e)))) }
  if (fam == "logit") {
    p <- plogis(eta)
    return(list(loss = -(y * plogis(eta, log.p = TRUE) + (1 - y) * plogis(-eta, log.p = TRUE)), d1 = p - y, w = pmax(p * (1 - p), 1e-12)))
  }
  ph <- dnorm(eta); l1 <- ph / pnorm(eta); l0 <- ph / pnorm(-eta)
  list(loss = ifelse(y == 1, -pnorm(eta, log.p = TRUE), -pnorm(-eta, log.p = TRUE)),
       d1 = ifelse(y == 1, -l1, l0), w = pmax(ifelse(y == 1, l1 * (eta + l1), l0 * (l0 - eta)), 1e-12))
}
objective <- function(fam, X, y, b, pen, lam) {
  eta <- b[1] + X %*% b[-1]
  pv <- if (pen == "ridge") lam * sum(b[-1]^2) else if (pen == "lasso") lam * sum(abs(b[-1])) else 0
  mean(loss_parts(fam, y, as.vector(eta))$loss) + pv
}
# Penalized fit: ridge by Newton steps, lasso by proximal Newton with coordinate descent.
fit_penalized <- function(fam, X, y, pen, lam) {
  n <- nrow(X); p <- ncol(X) + 1; Z <- cbind(1, X)
  b <- rep(0, p); if (fam == "gauss") b[1] <- mean(y)
  obj <- objective(fam, X, y, b, pen, lam)
  for (it in 1:200) {
    lp <- loss_parts(fam, y, as.vector(Z %*% b))
    g <- as.vector(crossprod(Z, lp$d1)) / n
    H <- crossprod(Z * lp$w, Z) / n
    if (pen == "ridge") {
      A <- H; diag(A)[-1] <- diag(A)[-1] + 2 * lam
      rhs <- -g; rhs[-1] <- rhs[-1] - 2 * lam * b[-1]
      theta <- b + solve(A, rhs)
    } else {
      theta <- b
      for (sweep in 1:100000) {
        maxch <- 0
        for (c in 1:p) {
          r <- H[c, c] * b[c] - g[c] - (sum(H[c, ] * (theta - b)) - H[c, c] * (theta[c] - b[c]))
          nv <- if (c == 1) r / H[c, c] else sign(r) * max(abs(r) - lam, 0) / H[c, c]
          maxch <- max(maxch, abs(nv - theta[c])); theta[c] <- nv
        }
        if (maxch < 1e-13) break
      }
    }
    step <- 1
    for (h in 1:40) {
      cand <- b + step * (theta - b); cobj <- objective(fam, X, y, cand, pen, lam)
      if (cobj <= obj + 1e-15) break
      step <- step / 2
    }
    change <- max(abs(cand - b)); b <- cand; obj <- cobj
    if (change < 1e-10) break
  }
  b
}
knn_predict <- function(Xtr, ytr, Xq, k) {
  # mean output of the k nearest training rows; ties broken by training row order (order() is stable)
  sapply(seq_len(nrow(Xq)), function(i) {
    d <- colSums((t(Xtr) - Xq[i, ])^2)
    mean(ytr[order(d)[1:k]])
  })
}
fit_predict <- function(spec, df, task, fit_rows, pred_list) {
  B <- builder(spec, df, fit_rows, task)
  y <- df[[if (task == "reg") REG_Y else CLS_Y]]
  Xf <- B(fit_rows); yf <- y[fit_rows]
  if (spec$type == "knn") return(list(beta = NULL, preds = lapply(pred_list, function(r) knn_predict(Xf, yf, B(r), spec$k))))
  fam <- if (task == "reg" || spec$type == "lpm") "gauss" else spec$type
  pen <- if (is.null(spec$pen)) "none" else spec$pen; lam <- if (is.null(spec$lam)) 0 else spec$lam
  if (pen == "none" || lam == 0) {
    dat <- data.frame(y = yf, Xf)
    m <- if (fam == "gauss") lm(y ~ ., data = dat) else
      glm(y ~ ., data = dat, family = binomial(link = fam), control = glm.control(epsilon = 1e-14, maxit = 100))
    b <- unname(coef(m))
  } else if (fam == "gauss" && pen == "ridge") {
    n <- length(yf); Z <- cbind(1, Xf); A <- crossprod(Z) / n
    diag(A)[-1] <- diag(A)[-1] + lam; b <- as.vector(solve(A, crossprod(Z, yf) / n))
  } else b <- fit_penalized(fam, Xf, yf, pen, lam)
  preds <- lapply(pred_list, function(r) {
    eta <- as.vector(b[1] + B(r) %*% b[-1])
    if (fam == "logit") plogis(eta) else if (fam == "probit") pnorm(eta) else eta
  })
  list(beta = b, preds = preds)
}

# ---------------------------------------------------------------------
# 3. Error measures
# ---------------------------------------------------------------------
rmse <- function(y, p) sqrt(mean((y - p)^2))
mse <- function(y, p) mean((y - p)^2)
acc <- function(y, p, t = 0.5) mean(as.integer(p >= t) == y)
auc <- function(y, s) { r <- rank(s); n1 <- sum(y == 1); n0 <- length(y) - n1; (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }

evaluate <- function(spec, df, task, S) {
  y <- df[[if (task == "reg") REG_Y else CLS_Y]]
  f <- fit_predict(spec, df, task, S$tr, list(S$tr, S$ho)); p_in <- f$preds[[1]]; p_ho <- f$preds[[2]]
  fv <- lapply(S$folds, function(fd) {
    pf <- fit_predict(spec, df, task, fd$train, list(fd$test))$preds[[1]]
    if (task == "reg") mse(y[fd$test], pf) else c(acc(y[fd$test], pf), auc(y[fd$test], pf))
  })
  out <- list(beta = f$beta, p_in = p_in, p_ho = p_ho)
  if (task == "reg") {
    out$inErr <- rmse(y[S$tr], p_in); out$cvErr <- sqrt(mean(unlist(fv))); out$holdErr <- rmse(y[S$ho], p_ho)
  } else {
    m <- do.call(rbind, fv)
    out$inAcc <- acc(y[S$tr], p_in); out$inAuc <- auc(y[S$tr], p_in)
    out$cvAcc <- mean(m[, 1]); out$cvAuc <- mean(m[, 2])
    out$holdAcc <- acc(y[S$ho], p_ho); out$holdAuc <- auc(y[S$ho], p_ho)
  }
  out
}

# ---------------------------------------------------------------------
# 4. Lambda grids and tuning (same folds as the benchmark)
# ---------------------------------------------------------------------
grid <- function(lo, hi, n = 25) c(0, 10^(lo + (hi - lo) * (0:(n - 1)) / (n - 1)))
lambda_grid <- function(spec, df, task, rows, pen) {
  if (pen == "lasso") {
    fam <- if (task == "reg" || spec$type == "lpm") "gauss" else spec$type
    X <- builder(spec, df, rows, task)(rows); y <- df[[if (task == "reg") REG_Y else CLS_Y]][rows]
    b0 <- if (fam == "gauss") mean(y) else if (fam == "logit") qlogis(mean(y)) else qnorm(mean(y))
    d1 <- loss_parts(fam, y, rep(b0, length(y)))$d1
    lmax <- max(abs(crossprod(X, d1) / length(y)))
    return(grid(log10(lmax) - 4, log10(lmax)))
  }
  if (task == "reg") grid(-3, 2) else grid(-4, 1)
}
tune_lambda <- function(spec, df, task, S, pen) {
  lams <- lambda_grid(spec, df, task, S$tr, pen)
  res <- lapply(lams, function(l) { s <- spec; s$pen <- pen; s$lam <- l; evaluate(s, df, task, S) })
  crit <- sapply(res, function(r) if (task == "reg") r$cvErr else -r$cvAcc)
  best <- max(which(crit <= min(crit)))  # ties -> larger lambda
  list(lam = lams[best], r = res[[best]])
}

# ---------------------------------------------------------------------
# 5. Run everything
# ---------------------------------------------------------------------
vals <- list()
S <- split_rows(part_air)
vals$reg_n_train <- length(S$tr); vals$reg_n_hold <- length(S$ho)
reg_specs <- list(Degree_1 = list(type = "poly", d = 1), Degree_2 = list(type = "poly", d = 2),
                  Degree_3 = list(type = "poly", d = 3), Degree_4 = list(type = "poly", d = 4),
                  Spline = list(type = "spline", knots = K_SPLINE), Multivariate_linear = list(type = "linear"),
                  Multivariate_kNN = list(type = "knn", k = K_REG))
bench <- list()
for (nm in names(reg_specs)) {
  r <- evaluate(reg_specs[[nm]], air, "reg", S); bench[[nm]] <- r
  if (nm == "Spline") {  # coefficients in the page's basis; the errors above come from ns()
    r$beta <- fit_predict(modifyList(reg_specs[[nm]], list(esl = TRUE)), air, "reg", S$tr, list(S$ho))$beta
  }
  if (!is.null(r$beta)) for (i in seq_along(r$beta)) vals[[sprintf("reg_%s_beta%d", nm, i - 1)]] <- r$beta[i]
  vals[[sprintf("reg_%s_in_rmse", nm)]] <- r$inErr; vals[[sprintf("reg_%s_cv_rmse", nm)]] <- r$cvErr
  vals[[sprintf("reg_%s_hold_rmse", nm)]] <- r$holdErr
}
kn <- spline_knots(air[[REG_KEY]][S$tr], K_SPLINE); allk <- c(kn$lo, kn$inner, kn$hi)
for (i in seq_along(allk)) vals[[sprintf("reg_spline_knot%d", i - 1)]] <- allk[i]
opt <- which.min(sapply(1:4, function(d) bench[[paste0("Degree_", d)]]$cvErr))
vals$reg_optimal_degree <- opt
for (pen in c("ridge", "lasso")) {
  for (m in list(list(nm = "poly", spec = list(type = "poly", d = opt), base = paste0("Degree_", opt)),
                 list(nm = "linear", spec = list(type = "linear"), base = "Multivariate_linear"))) {
    t <- tune_lambda(m$spec, air, "reg", S, pen); p <- sprintf("regtune_%s_%s", m$nm, pen)
    vals[[paste0(p, "_value")]] <- t$lam
    vals[[paste0(p, "_hold_before")]] <- bench[[m$base]]$holdErr; vals[[paste0(p, "_hold_after")]] <- t$r$holdErr
    for (i in seq_along(t$r$beta)) vals[[sprintf("%s_beta%d", p, i - 1)]] <- t$r$beta[i]
  }
}
sres <- lapply(1:5, function(q) evaluate(list(type = "spline", knots = q), air, "reg", S))
qb <- which.min(sapply(sres, function(r) r$cvErr))  # ties -> fewer knots
vals$regtune_spline_tune_value <- qb
vals$regtune_spline_tune_hold_before <- bench$Spline$holdErr; vals$regtune_spline_tune_hold_after <- sres[[qb]]$holdErr
cat("Tuning regression kNN (k = 1..40)...\n")
kres <- lapply(1:40, function(k) evaluate(list(type = "knn", k = k), air, "reg", S))
cvk <- sapply(kres, function(r) r$cvErr); kb <- max(which(cvk <= min(cvk)))
vals$regtune_knn_tune_value <- kb
vals$regtune_knn_tune_hold_before <- bench$Multivariate_kNN$holdErr; vals$regtune_knn_tune_hold_after <- kres[[kb]]$holdErr

S <- split_rows(part_hot); yh <- hot[[CLS_Y]][S$ho]
vals$cls_n_train <- length(S$tr); vals$cls_n_hold <- length(S$ho)
cb <- list()
for (nm in c("lpm", "logit", "probit", "knn")) {
  sp <- if (nm == "knn") list(type = "knn", k = K_CLS) else list(type = nm)
  r <- evaluate(sp, hot, "cls", S); cb[[nm]] <- r
  if (!is.null(r$beta)) for (i in seq_along(r$beta)) vals[[sprintf("cls_%s_beta%d", nm, i - 1)]] <- r$beta[i]
  for (k in c("inAcc", "cvAcc", "holdAcc", "inAuc", "cvAuc", "holdAuc")) vals[[sprintf("cls_%s_%s", nm, k)]] <- r[[k]]
  h <- as.integer(r$p_ho >= 0.5)
  vals[[sprintf("cls_%s_hold_tn", nm)]] <- sum(h == 0 & yh == 0); vals[[sprintf("cls_%s_hold_fp", nm)]] <- sum(h == 1 & yh == 0)
  vals[[sprintf("cls_%s_hold_fn", nm)]] <- sum(h == 0 & yh == 1); vals[[sprintf("cls_%s_hold_tp", nm)]] <- sum(h == 1 & yh == 1)
}
vals$cls_lpm_out_of_range_train <- sum(cb$lpm$p_in < 0 | cb$lpm$p_in > 1)
vals$cls_lpm_out_of_range_hold <- sum(cb$lpm$p_ho < 0 | cb$lpm$p_ho > 1)
for (nm in c("lpm", "logit", "probit")) for (pen in c("ridge", "lasso")) {
  t <- tune_lambda(list(type = nm), hot, "cls", S, pen); p <- sprintf("clstune_%s_%s", nm, pen)
  vals[[paste0(p, "_value")]] <- t$lam
  vals[[paste0(p, "_hold_acc_before")]] <- cb[[nm]]$holdAcc; vals[[paste0(p, "_hold_acc_after")]] <- t$r$holdAcc
  vals[[paste0(p, "_hold_auc_before")]] <- cb[[nm]]$holdAuc; vals[[paste0(p, "_hold_auc_after")]] <- t$r$holdAuc
  for (i in seq_along(t$r$beta)) vals[[sprintf("%s_beta%d", p, i - 1)]] <- t$r$beta[i]
}
ks <- seq(1, 51, 2)
kres <- lapply(ks, function(k) evaluate(list(type = "knn", k = k), hot, "cls", S))
cva <- sapply(kres, function(r) r$cvAcc); kb <- max(which(cva >= max(cva)))
vals$clstune_knn_tune_value <- ks[kb]
vals$clstune_knn_tune_hold_acc_before <- cb$knn$holdAcc; vals$clstune_knn_tune_hold_acc_after <- kres[[kb]]$holdAcc
vals$clstune_knn_tune_hold_auc_before <- cb$knn$holdAuc; vals$clstune_knn_tune_hold_auc_after <- kres[[kb]]$holdAuc

# ---------------------------------------------------------------------
# 6. Compare with the page (3 significant digits)
# ---------------------------------------------------------------------
sv <- sapply(page$name, function(n) if (is.null(vals[[n]])) NA else vals[[n]])
diff <- sv - page$value
ok <- !is.na(sv) & (abs(diff) <= 5e-4 * abs(page$value) | abs(diff) < 1e-8)
not_in_R <- is.na(sv)
tab <- data.frame(value = page$name, script = signif(sv, 7), page = signif(page$value, 7),
                  difference = signif(diff, 3), flag = ifelse(ok, "", ifelse(not_in_R, "  (not computed)", "  <-- CHECK")))
options(width = 150); print(tab, row.names = FALSE)
cat(sprintf("\n%d values compared; %d differ beyond three significant digits; %d not computed in R.\n",
            sum(!not_in_R), sum(!ok & !not_in_R), sum(not_in_R)))
cat("Note: the spline's errors are computed with R's own basis, splines::ns(), as an independent check;\n",
    "its coefficients are reported in the page's basis (ESL eq. 5.4-5.5) so they can be compared.\n")
write.csv(tab, "scripts/r_check.csv", row.names = FALSE)
