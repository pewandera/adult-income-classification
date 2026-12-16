# ============================================================
# scripts/03_interpret.R
# Covers: Q4(a) Interpretation of final model & comparison of
#             interpretability (SVM, DNN vs logistic)
#         Q4(b) Limitations notes (for report)
#         Q5(a) Save final model bundle + preprocessing and
#             demonstrate reloading
# ============================================================

# ---- Chunk A: Setup and Q4(a) Interpretation ----

Sys.setenv(TF_CPP_MIN_LOG_LEVEL = "2")

library(tidymodels)
library(keras3)
library(dplyr)
library(ggplot2)

splits <- readRDS("data/splits_and_recipe.rds")
models <- readRDS("models/all_models.rds")

train_set    <- splits$train
valid_set    <- splits$valid
test_set     <- splits$test
rec_prepped  <- models$rec_prepped
best_name    <- models$best_model_name

cat("Final model selected:", best_name, "\n")

# Helper: positive-class AUC (">50K")
auc_pos <- function(truth, prob) {
  d <- tibble(truth = factor(truth, levels = c(">50K", "<=50K")), prob = prob)
  roc_auc(d, truth = truth, prob)$.estimate
}

# ------------------------------------------------------------
# 1. Benchmark interpretability: penalised logistic coefficients
# ------------------------------------------------------------
log_coefs <- tidy(models$log_final_wf) %>%
  filter(term != "(Intercept)") %>%
  mutate(odds_ratio = exp(estimate)) %>%
  arrange(desc(abs(estimate)))

write.csv(log_coefs, "reports/q4a_logistic_coefficients.csv", row.names = FALSE)
cat("\nTop 15 penalised logistic coefficients by |log-odds|:\n")
print(head(log_coefs, 15))

# ------------------------------------------------------------
# 2. Interpret the selected DNN via grouped permutation importance
#    on the 12 ORIGINAL predictors (validation set only)
# ------------------------------------------------------------
# Why grouped? One-hot dummy columns split the signal of categorical
# predictors. Permuting the original raw column and re-baking the recipe
# measures the full contribution of that predictor to the DNN.
dnn_model <- load_model("models/dnn_model.keras")

valid_baked <- bake(rec_prepped, new_data = valid_set) |>
  select(-income) |> as.matrix()
base_prob <- as.numeric(predict(dnn_model, valid_baked))
base_auc  <- auc_pos(valid_set$income, base_prob)
cat("\nBaseline DNN validation AUC:", round(base_auc, 4), "\n")

orig_predictors <- setdiff(names(valid_set), "income")
set.seed(42)

perm_importance <- sapply(orig_predictors, function(var) {
  perm_df <- valid_set
  perm_df[[var]] <- sample(perm_df[[var]])   # break association with income
  x_perm <- bake(rec_prepped, new_data = perm_df) |>
    select(-income) |> as.matrix()
  prob_perm <- as.numeric(predict(dnn_model, x_perm))
  auc_perm  <- auc_pos(valid_set$income, prob_perm)
  base_auc - auc_perm                        # drop in validation ROC-AUC
})

imp_tbl <- tibble(
  predictor  = names(perm_importance),
  auc_drop   = as.numeric(perm_importance)
) %>%
  arrange(desc(auc_drop))

cat("\nQ4(a) DNN grouped permutation importance (drop in validation ROC-AUC):\n")
print(imp_tbl)

write.csv(imp_tbl, "reports/q4a_dnn_permutation_importance.csv", row.names = FALSE)

p_imp <- ggplot(imp_tbl, aes(reorder(predictor, auc_drop), auc_drop)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(title = "Q4(a) DNN permutation importance (validation ROC-AUC drop)",
       x = NULL, y = "Drop in ROC-AUC") +
  theme_minimal()
print(p_imp)
ggsave("reports/q4a_dnn_permutation_importance.png", p_imp,
       width = 8, height = 6)

# ------------------------------------------------------------
# Q4(b) Limitations, assumptions and biases (report notes)
# ------------------------------------------------------------
# Use these points in the report:
# 1. Data: 1994 US Census extract (32,561 rows); income top-coded at 50K;
#    "?" missingness in workclass, occupation, native_country imputed on
#    training data.
# 2. Sampling/measurement bias: survey/self-reported income; non-random
#    missingness; historical 1994 labour market.
# 3. Sensitive predictors: sex, race, marital_status, native_country are used.
#    Permutation importance shows their contribution; including them does not
#    make the model fair. Predictions may reproduce historical disparities.
# 4. Predictive vs causal: all coefficients and importance scores are
#    associations, not causal effects.
# 5. Class imbalance: 24.1% >50K. Threshold selected on validation to
#    maximise F1 (0.35 for DNN); cost of FP vs FN was not provided.
# 6. Generalisation: random split, not temporal; external validation needed
#    before deployment in another population or year.
# 7. DNN optimisation variance: random seed fixed at 42; different seeds may
#    yield small AUC variations.
# 8. SVM fitted on 6,000-row training subsample due to O(n^2) cost; logistic
#    and DNN used the full 19,536-row training set.

# ---- Chunk B: Q5(a) Save final model bundle + preprocessing and reload ----

# Save the final model bundle so that a new data frame can be passed directly
# to the prediction function in the Shiny app (Q5(b)).

# 1. Determine final model components from models$best_model_name

best_name <- models$best_model_name
cat("Building deployment bundle for:", best_name, "\n")

# Ensure the Keras file exists and record its path
dnn_path <- "models/dnn_model.keras"
stopifnot(file.exists(dnn_path))

# Training factor levels for the 7 categorical predictors (for app dropdowns)
cat_levels <- lapply(
  train_set[, sapply(train_set, is.factor) & names(train_set) != "income"],
  levels
)

# Bundle: everything required to go from raw observation -> prediction
model_bundle <- list(
  model_type        = best_name,
  threshold         = models$thresholds$dnn,   # 0.35 selected on validation
  positive_class    = ">50K",
  negative_class    = "<=50K",
  recipe            = models$rec_prepped,      # fitted preprocessing (impute, log, normalize, dummy, zv)
  dnn_model_path    = dnn_path,
  log_final_wf      = models$log_final_wf,     # kept for reference / comparison
  svm_final_wf      = models$svm_final_wf,     # kept for reference / comparison
  categorical_levels = cat_levels,
  numeric_ranges    = list(
    age            = range(train_set$age, na.rm = TRUE),
    education_num  = range(train_set$education_num, na.rm = TRUE),
    capital_gain   = range(train_set$capital_gain, na.rm = TRUE),
    capital_loss   = range(train_set$capital_loss, na.rm = TRUE),
    hours_per_week = range(train_set$hours_per_week, na.rm = TRUE)
  ),
  session_info_file = "reports/session_info.txt"
)

saveRDS(model_bundle, "models/model_bundle.rds")
cat("Saved models/model_bundle.rds\n")

# 2. Demonstrate reloading and predicting on 5 unseen test rows (Q5(a) requirement)
reloaded <- readRDS("models/model_bundle.rds")
dnn_reloaded <- load_model(reloaded$dnn_model_path)

predict_from_bundle <- function(bundle, dnn_model, new_data) {
  baked <- bake(bundle$recipe, new_data = new_data) |>
    select(-income) |> as.matrix()
  as.numeric(predict(dnn_model, baked))
}

unseen <- test_set[1:5, ]
probs_unseen <- predict_from_bundle(reloaded, dnn_reloaded, unseen)

reload_check <- tibble(
  row          = 1:5,
  actual       = as.character(unseen$income),
  probability  = round(probs_unseen, 4),
  predicted    = ifelse(probs_unseen >= reloaded$threshold, ">50K", "<=50K"),
  threshold    = reloaded$threshold
)

cat("\nQ5(a) Reload verification on 5 unseen test observations:\n")
print(reload_check)

write.csv(reload_check, "reports/q5a_reload_check.csv", row.names = FALSE)
write.csv(reload_check, "reports/q5c_unseen_predictions.csv", row.names = FALSE)

cat("\n=== Q5(a) COMPLETE: model_bundle.rds saved and verified ===\n")