# =====================================================================
#  MACHINE LEARNING FOR PATHOGEN GENOMES: A TUNABLE FRAMEWORK IN R
#  Predict a yes/no trait (e.g. drug resistance) from SNP data
#  M.Sc. Microbiology | Advanced Topics in Microbiology-I
# ---------------------------------------------------------------------
#  Companion to: Perez et al. 2026, Trends in Microbiology
#  (Machine learning methods to decipher the evolutionary dynamics
#  of microbial pathogens).
#
#  What it does: trains three methods from the paper's Box 1
#  (logistic regression, random forest, SVM), scores them with a
#  RANDOM split and an HONEST lineage split, and reports metrics with
#  95% confidence intervals.
#
#  All data below are SIMULATED for teaching. Swap in your own in
#  SECTION 1 (instructions inside). Not for clinical use.
#
#  HOW TO USE: open in RStudio, run each block with Ctrl+Enter, read
#  the comments, change the SETTINGS block, run again.
# =====================================================================

# ---------------------------------------------------------------------
#  SETTINGS  (the only block you need to edit)
# ---------------------------------------------------------------------
set.seed(123)                 # reproducible
USE_OWN_DATA <- FALSE         # TRUE = read your own files (see Section 1)
FEATURES_FILE <- "features.csv"  # rows = isolates (id in col 1), cols = SNPs 0/1
LABELS_FILE   <- "labels.csv"    # columns: isolate, label (0/1), lineage
N_FOLDS       <- 5            # cross-validation folds
N_TREES       <- 300          # random forest size
SVM_COST      <- 1            # SVM penalty (larger = fits training harder)
N_BOOT        <- 500          # bootstrap resamples for confidence intervals
THRESHOLD     <- 0.5          # probability above which we call 'resistant'

library(randomForest)         # random forest
library(e1071)                # SVM
library(pROC)                 # AUC

# ---------------------------------------------------------------------
# SECTION 1: GET THE DATA
# Simulated isolates: 12 lineages, 200 SNPs, 8 SNPs truly cause resistance.
# Relatives share background SNPs, so a random split LEAKS (a test isolate
# has a near-identical twin in training).
# ---------------------------------------------------------------------
cat("\nSECTION 1: DATA\n")
if (!USE_OWN_DATA) {
  n <- 600; p <- 200; n_lin <- 12; n_causal <- 8
  lineage <- sample(1:n_lin, n, replace = TRUE)
  lin_profile <- matrix(rbinom(n_lin * p, 1, 0.3), n_lin, p)
  X <- lin_profile[lineage, ]
  flip <- matrix(rbinom(n * p, 1, 0.03), n, p)
  X <- abs(X - flip)                           # a few private mutations
  causal <- sample(1:p, n_causal)
  lin_bias <- rnorm(n_lin, 0, 0.6)[lineage]    # lineage alone shifts risk (the trap)
  score <- rowSums(X[, causal]) - n_causal * 0.3 + lin_bias + rnorm(n, 0, 0.7)
  y <- as.integer(score > 0.5)
  colnames(X) <- paste0("snp", 1:p)
  dat <- data.frame(y = y, lineage = lineage, X)
} else {
  f <- read.csv(FEATURES_FILE, row.names = 1)
  l <- read.csv(LABELS_FILE, row.names = 1)
  l <- l[rownames(f), ]
  dat <- data.frame(y = l$label, lineage = l$lineage, f)
}
snps <- setdiff(names(dat), c("y", "lineage"))
cat("Isolates:", nrow(dat), "| SNPs:", length(snps), "\n")
cat("Resistant:", sum(dat$y), "| Susceptible:", sum(dat$y == 0), "\n")
cat("Lineages:", length(unique(dat$lineage)), "\n")

# ---------------------------------------------------------------------
# SECTION 2: TWO WAYS TO SPLIT INTO 'LEARN' AND 'LOCKED TEST' PILES
# random  : any isolate can land in any fold (relatives on both sides)
# grouped : whole lineages go to one fold together (test is truly new)
# ---------------------------------------------------------------------
cat("\nSECTION 2: SPLITS\n")
random_folds <- sample(rep(1:N_FOLDS, length.out = nrow(dat)))
lin_ids <- sample(unique(dat$lineage))
lin_fold <- setNames(rep(1:N_FOLDS, length.out = length(lin_ids)), lin_ids)
grouped_folds <- lin_fold[as.character(dat$lineage)]
cat("Random folds sizes: ", table(random_folds), "\n")
cat("Grouped folds sizes:", table(grouped_folds), "\n")

# ---------------------------------------------------------------------
# SECTION 3: THE THREE METHODS (each returns P(resistant) for new rows)
# Add a method: write another function with the same two inputs.
# ---------------------------------------------------------------------
fit_predict_logistic <- function(train, test) {
  m <- suppressWarnings(glm(y ~ ., data = train[, c("y", snps)], family = binomial))
  suppressWarnings(predict(m, test[, snps], type = "response"))
}
fit_predict_rf <- function(train, test) {
  m <- randomForest(x = train[, snps], y = factor(train$y), ntree = N_TREES)
  predict(m, test[, snps], type = "prob")[, "1"]
}
fit_predict_svm <- function(train, test) {
  m <- svm(x = train[, snps], y = factor(train$y), kernel = "radial",
           cost = SVM_COST, probability = TRUE)
  pr <- predict(m, test[, snps], probability = TRUE)
  attr(pr, "probabilities")[, "1"]
}
methods <- list("Logistic regression" = fit_predict_logistic,
                "Random forest"       = fit_predict_rf,
                "SVM"                 = fit_predict_svm)

# ---------------------------------------------------------------------
# SECTION 4: CROSS-VALIDATION
# Every isolate is scored only by a model that NEVER saw it.
# ---------------------------------------------------------------------
cat("\nSECTION 4: CROSS-VALIDATION (this takes a minute)\n")
cv_predict <- function(folds, fit_fun) {
  oof <- rep(NA_real_, nrow(dat))
  for (k in sort(unique(folds))) {
    test_i <- which(folds == k)
    oof[test_i] <- fit_fun(dat[-test_i, ], dat[test_i, ])
  }
  oof
}
preds <- list()
for (split_name in c("random", "grouped")) {
  folds <- if (split_name == "random") random_folds else grouped_folds
  for (m in names(methods)) {
    cat("  ", split_name, "-", m, "\n")
    preds[[paste(split_name, m, sep = " | ")]] <- cv_predict(folds, methods[[m]])
  }
}

# ---------------------------------------------------------------------
# SECTION 5: SCORES WITH 95% CONFIDENCE INTERVALS
# Sensitivity  = resistant isolates correctly caught
# Specificity  = susceptible isolates correctly cleared
# Brier score  = mean (probability - outcome)^2, lower is better
# ---------------------------------------------------------------------
score_one <- function(y, p) {
  call <- as.integer(p >= THRESHOLD)
  sens <- sum(call == 1 & y == 1) / max(sum(y == 1), 1)
  spec <- sum(call == 0 & y == 0) / max(sum(y == 0), 1)
  c(sensitivity = sens, specificity = spec,
    balanced_acc = (sens + spec) / 2,
    brier = mean((p - y)^2),
    auc = as.numeric(auc(roc(y, p, quiet = TRUE))))
}
cat("\nSECTION 5: RESULTS\n")
results <- do.call(rbind, lapply(names(preds), function(nm) {
  p <- preds[[nm]]
  est <- score_one(dat$y, p)
  boots <- t(replicate(N_BOOT, {
    i <- sample(nrow(dat), replace = TRUE)
    score_one(dat$y[i], p[i])
  }))
  lo <- apply(boots, 2, quantile, 0.025)
  hi <- apply(boots, 2, quantile, 0.975)
  data.frame(run = nm,
             balanced_acc = round(est["balanced_acc"], 3),
             bal_95CI = sprintf("%.2f-%.2f", lo["balanced_acc"], hi["balanced_acc"]),
             brier = round(est["brier"], 3),
             auc = round(est["auc"], 3),
             sensitivity = round(est["sensitivity"], 3),
             specificity = round(est["specificity"], 3))
}))
rownames(results) <- NULL
print(results)
write.csv(results, "pathogen_ml_results.csv", row.names = FALSE)

# ---------------------------------------------------------------------
# SECTION 6: THE PICTURE (the point of the exercise)
# Same models, same data. Only the split differs.
# ---------------------------------------------------------------------
cat("\nSECTION 6: LEAKAGE PLOT\n")
bal <- setNames(results$balanced_acc, results$run)
mat <- rbind(
  Random  = bal[paste("random",  names(methods), sep = " | ")],
  Grouped = bal[paste("grouped", names(methods), sep = " | ")])
colnames(mat) <- names(methods)
barplot(mat, beside = TRUE, ylim = c(0, 1),
        col = c("lightblue", "tomato"), border = "white",
        main = "Balanced accuracy: random split vs lineage split",
        ylab = "Balanced accuracy")
abline(h = 0.5, lty = 2)
legend("topright", legend = c("Random split (leaky)", "Lineage split (honest)"),
       fill = c("lightblue", "tomato"), bty = "n")

# ---------------------------------------------------------------------
# SECTION 7: WHICH SNPs MATTERED? (random forest importance)
# ---------------------------------------------------------------------
cat("\nSECTION 7: IMPORTANT SNPs\n")
rf_all <- randomForest(x = dat[, snps], y = factor(dat$y), ntree = N_TREES,
                       importance = TRUE)
imp <- sort(importance(rf_all)[, "MeanDecreaseGini"], decreasing = TRUE)
print(head(imp, 10))
if (!USE_OWN_DATA) cat("True causal SNPs (simulation only):", colnames(X)[sort(causal)], "\n")

# =====================================================================
#  EXERCISES: complete these yourself
# =====================================================================

# 1. Change THRESHOLD to 0.3. Which of sensitivity / specificity goes up?


# 2. Set SVM_COST to 10. Does the random-split score rise while the
#    lineage-split score does not? What does that say about overfitting?


# 3. Add a method of your own (e.g. a single decision tree) to SECTION 3.


# 4. Set USE_OWN_DATA <- TRUE with your isolates. Is the gap between the
#    random and lineage split larger or smaller than here?

# ---------------------------------------------------------------------
#  End of script.  Save your script and your session:
#  sessionInfo()
