# ============================================================
# scripts/02_models.R
# Covers: Q2(a) Third model: Penalised logistic regression (glmnet)
#         Q2(b) Support Vector Machine (linear + RBF kernel)
#         Q2(c) Deep Neural Network (1, 2, 3 hidden layers)
#         Q2(d) Model complexity & bias-variance diagnostic
#         Q3(a) Validation strategy (5-fold CV + validation + test)
#         Q3(b) Held-out test comparison & final model selection
# ============================================================

# ---- Chunk A: Setup, Q3(a) CV folds, Q2(a) Penalised logistic ----

Sys.setenv(TF_CPP_MIN_LOG_LEVEL = "2")

library(tidymodels)
library(keras3)
library(dplyr)
library(ggplot2)

set.seed(42)

splits <- readRDS("data/splits_and_recipe.rds")
train_set    <- splits$train
valid_set    <- splits$valid
test_set     <- splits$test
adult_recipe <- splits$recipe
rec_prepped  <- splits$rec_prepped

# Helper: extract the positive-class (" >50K ") probability as a plain vector
get_pos_prob <- function(wf, new_data) {
  p <- predict(wf, new_data, type = "prob")
  pos_col <- grep(">50K", names(p), value = TRUE, fixed = TRUE)
  if (length(pos_col) != 1) pos_col <- names(p)[ncol(p)]
  as.numeric(p[[pos_col]])
}

# Q3(a) Validation strategy:
# - 60/20/20 stratified split (Script 01)
# - 5-fold stratified CV on training set for tuning
# - Validation set for model comparison and early stopping
# - Test set used ONCE at the end (Q3(b))
folds <- vfold_cv(train_set, v = 5, strata = income)

# Primary metric: ROC-AUC
metric_primary <- metric_set(roc_auc)

# ------------------------------------------------------------
# Q2(a) Third model: Penalised logistic regression (elastic net)
# ------------------------------------------------------------
log_spec <- logistic_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet")

log_wf <- workflow(preprocessor = adult_recipe, spec = log_spec)

log_grid <- grid_regular(
  penalty(range = c(-5, 0)),
  mixture(range = c(0, 1)),
  levels = 5
)

log_tuned <- tune_grid(
  log_wf,
  resamples = folds,
  grid = log_grid,
  metrics = metric_primary
)

cat("\n=== Q2(a) Best penalised logistic regression by CV ROC-AUC ===\n")
print(show_best(log_tuned, metric = "roc_auc", n = 5))

log_best <- select_best(log_tuned, metric = "roc_auc")
log_final_wf <- finalize_workflow(log_wf, log_best) %>%
  fit(data = train_set)

log_valid_probs <- tibble(
  income   = valid_set$income,
  .pred_pos = get_pos_prob(log_final_wf, valid_set)
)

cat("\nQ2(a) Validation ROC-AUC (penalised logistic):\n")
print(roc_auc(log_valid_probs, truth = income, .pred_pos))
log_valid_auc <- roc_auc(log_valid_probs, truth = income, .pred_pos)$.estimate
cat("Q2(a) Validation ROC-AUC (penalised logistic):", round(log_valid_auc, 4), "\n")


# ---- Chunk B: Q2(b) Support Vector Machine (linear vs RBF) ----
install.packages("kernlab")
library(kernlab)
set.seed(42)

# Stratified 6,000-row subsample of the training set for SVM tuning and fitting.
# kernlab uses an O(n^2) kernel matrix; 6,000 rows keeps compute tractable.
# Both kernels are tuned and fitted on the same subsample for a fair comparison.
sub_split <- initial_split(train_set, prop = 6000 / nrow(train_set), strata = income)
svm_sub   <- training(sub_split)

cat("\nSVM tuning/fitting subsample size:", nrow(svm_sub), "\n")
cat("Proportion >50K in subsample:",
    round(mean(svm_sub$income == ">50K"), 3), "\n")

folds_svm <- vfold_cv(svm_sub, v = 3, strata = income)

# --- 1. Linear SVM (kernlab engine, Platt-scaled probabilities) ---
svm_linear_spec <- svm_linear(cost = tune()) %>%
  set_mode("classification") %>%
  set_engine("kernlab", prob.model = TRUE)

svm_linear_wf <- workflow(preprocessor = adult_recipe, spec = svm_linear_spec)

svm_linear_tuned <- tune_grid(
  svm_linear_wf,
  resamples = folds_svm,
  grid = grid_regular(cost(range = c(-3, 3)), levels = 4),
  metrics = metric_primary
)

cat("\n=== Q2(b) Linear SVM CV ROC-AUC (subsample) ===\n")
print(show_best(svm_linear_tuned, metric = "roc_auc", n = 4))

# --- 2. RBF SVM (kernlab engine, Platt-scaled probabilities) ---
svm_rbf_spec <- svm_rbf(cost = tune(), rbf_sigma = tune()) %>%
  set_mode("classification") %>%
  set_engine("kernlab", prob.model = TRUE)

svm_rbf_wf <- workflow(preprocessor = adult_recipe, spec = svm_rbf_spec)

set.seed(42)
svm_rbf_tuned <- tune_grid(
  svm_rbf_wf,
  resamples = folds_svm,
  grid = grid_random(
    cost(range = c(-2, 2)),
    rbf_sigma(range = c(-4, 0)),
    size = 6
  ),
  metrics = metric_primary
)

cat("\n=== Q2(b) RBF SVM CV ROC-AUC (subsample) ===\n")
print(show_best(svm_rbf_tuned, metric = "roc_auc", n = 4))

# --- 3. Kernel comparison and final SVM fit ---
best_linear_auc <- show_best(svm_linear_tuned, metric = "roc_auc", n = 1)$mean
best_rbf_auc    <- show_best(svm_rbf_tuned,    metric = "roc_auc", n = 1)$mean

cat("\nKernel comparison on the same 6,000-row training subsample:\n")
cat("Linear AUC:", round(best_linear_auc, 4),
    " RBF AUC:", round(best_rbf_auc, 4), "\n")

if (best_rbf_auc > best_linear_auc + 0.005) {
  svm_best <- select_best(svm_rbf_tuned, metric = "roc_auc")
  svm_final_wf <- finalize_workflow(svm_rbf_wf, svm_best) %>%
    fit(data = svm_sub)
  svm_kernel_choice <- "RBF"
  svm_fit_note <- "RBF fitted on 6,000-row stratified training subsample (kernlab)"
} else {
  svm_best <- select_best(svm_linear_tuned, metric = "roc_auc")
  svm_final_wf <- finalize_workflow(svm_linear_wf, svm_best) %>%
    fit(data = svm_sub)
  svm_kernel_choice <- "Linear"
  svm_fit_note <- "Linear fitted on 6,000-row stratified training subsample (kernlab)"
}

cat("Q2(b) Selected kernel:", svm_kernel_choice, "\n")
cat("Fit note:", svm_fit_note, "\n")
print(svm_best)

# Validation ROC-AUC
svm_valid_probs <- tibble(
  income    = valid_set$income,
  .pred_pos = get_pos_prob(svm_final_wf, valid_set)
)

cat("\nQ2(b) Validation ROC-AUC (SVM):\n")
print(roc_auc(svm_valid_probs, truth = income, .pred_pos))

svm_valid_auc <- roc_auc(svm_valid_probs, truth = income, .pred_pos)$.estimate

auc_pos <- function(truth, prob) {
  d <- tibble(truth = factor(truth, levels = c(">50K", "<=50K")), prob = prob)
  roc_auc(d, truth = truth, prob)$.estimate
}

log_valid_auc <- auc_pos(valid_set$income, log_valid_probs$.pred_pos)
svm_valid_auc <- auc_pos(valid_set$income, svm_valid_probs$.pred_pos)

cat("Penalised logistic validation AUC:", round(log_valid_auc, 4), "\n")
cat("SVM validation AUC:", round(svm_valid_auc, 4), "\n")

# ---- Chunk C: Q2(c) Deep Neural Network ----

# Correct AUC helper: positive event is ">50K"
auc_pos <- function(truth, prob) {
  d <- tibble(truth = factor(truth, levels = c(">50K", "<=50K")), prob = prob)
  roc_auc(d, truth = truth, prob)$.estimate
}

# Confirm the corrected validation AUCs for the previous two models
log_valid_auc <- auc_pos(valid_set$income, log_valid_probs$.pred_pos)
svm_valid_auc <- auc_pos(valid_set$income, svm_valid_probs$.pred_pos)
cat("\nValidation AUCs so far:\n")
cat("Penalised logistic:", round(log_valid_auc, 4), "\n")
cat("SVM               :", round(svm_valid_auc, 4), "\n")

# Bake matrices using the prepped recipe (training statistics only)
x_train <- bake(rec_prepped, new_data = train_set) |> select(-income) |> as.matrix()
x_valid <- bake(rec_prepped, new_data = valid_set) |> select(-income) |> as.matrix()
x_test  <- bake(rec_prepped, new_data = test_set)  |> select(-income) |> as.matrix()

y_train <- as.numeric(train_set$income == ">50K")
y_valid <- as.numeric(valid_set$income == ">50K")
y_test  <- as.numeric(test_set$income  == ">50K")

cat("DNN input:", ncol(x_train), "features;", nrow(x_train), "training rows\n")

# Architecture builder: 1, 2, or 3 hidden layers (64, 32, 16), ReLU, dropout,
# sigmoid output, binary cross-entropy loss, Adam optimiser
build_dnn <- function(n_layers, units = c(64, 32, 16), dropout = 0.2,
                      input_dim = ncol(x_train)) {
  inputs <- keras_input(shape = input_dim)
  x <- inputs
  x <- x |> layer_dense(units = units[1], activation = "relu")
  if (dropout > 0) x <- x |> layer_dropout(rate = dropout)
  if (n_layers >= 2) {
    x <- x |> layer_dense(units = units[2], activation = "relu")
    if (dropout > 0) x <- x |> layer_dropout(rate = dropout)
  }
  if (n_layers >= 3) {
    x <- x |> layer_dense(units = units[3], activation = "relu")
    if (dropout > 0) x <- x |> layer_dropout(rate = dropout)
  }
  outputs <- x |> layer_dense(units = 1, activation = "sigmoid")
  model <- keras_model(inputs = inputs, outputs = outputs)
  model |> compile(
    loss = "binary_crossentropy",
    optimizer = optimizer_adam(learning_rate = 0.001),
    metrics = c("accuracy")
  )
  model
}

dnn_results <- list()
hist_list   <- list()

for (k in 1:3) {
  set.seed(42)
  keras3::set_random_seed(42)
  
  model_k <- build_dnn(n_layers = k)
  
  hist_k <- model_k |> fit(
    x = x_train, y = y_train,
    epochs = 40,
    batch_size = 256,
    validation_data = list(x_valid, y_valid),
    verbose = 0,
    callbacks = list(
      callback_early_stopping(
        monitor = "val_loss", mode = "min",
        patience = 6, restore_best_weights = TRUE
      )
    )
  )
  
  train_prob_k <- as.numeric(predict(model_k, x_train))
  valid_prob_k <- as.numeric(predict(model_k, x_valid))
  
  train_auc_k <- auc_pos(train_set$income, train_prob_k)
  valid_auc_k <- auc_pos(valid_set$income, valid_prob_k)
  
  dnn_results[[paste0("layers_", k)]] <- list(
    model = model_k, train_auc = train_auc_k, valid_auc = valid_auc_k
  )
  
  # Keras3 history metrics (fallback to $history if needed)
  met <- hist_k$metrics
  if (is.null(met)) met <- hist_k$history
  hdf <- as.data.frame(met)
  hdf$epoch  <- seq_len(nrow(hdf))
  hdf$layers <- k
  hist_list[[paste0("layers_", k)]] <- hdf
  
  cat("Q2(c) Hidden layers:", k,
      " Train AUC:", round(train_auc_k, 4),
      " Valid AUC:", round(valid_auc_k, 4), "\n")
}

best_dnn_name <- names(which.max(sapply(dnn_results, `[[`, "valid_auc")))
best_dnn <- dnn_results[[best_dnn_name]]
cat("Q2(c) Selected DNN architecture:", best_dnn_name, "\n")

# Training and validation curves for all three architectures
hist_all <- bind_rows(hist_list)

p_loss <- ggplot(hist_all, aes(epoch, loss, colour = factor(layers))) +
  geom_line() +
  geom_line(aes(y = val_loss, linetype = "validation")) +
  labs(title = "Q2(c) DNN training and validation loss",
       y = "Binary cross-entropy", colour = "Hidden layers") +
  theme_minimal()
ggsave("reports/q2c_dnn_loss.png", p_loss, width = 8, height = 5)

p_acc <- ggplot(hist_all, aes(epoch, accuracy, colour = factor(layers))) +
  geom_line() +
  geom_line(aes(y = val_accuracy, linetype = "validation")) +
  labs(title = "Q2(c) DNN training and validation accuracy",
       y = "Accuracy", colour = "Hidden layers") +
  theme_minimal()
ggsave("reports/q2c_dnn_accuracy.png", p_acc, width = 8, height = 5)

# Save the selected DNN and metadata
save_model(best_dnn$model, "models/dnn_model.keras")
saveRDS(
  list(
    best_dnn_name = best_dnn_name,
    train_auc     = best_dnn$train_auc,
    valid_auc     = best_dnn$valid_auc,
    summary       = lapply(dnn_results, function(z) {
      list(train_auc = z$train_auc, valid_auc = z$valid_auc)
    })
  ),
  "models/dnn_meta.rds"
)
cat("DNN model saved to models/dnn_model.keras\n")

# ---- Chunk D: Q2(d) Complexity/Bias-Variance + Q3(b) Test Comparison ----

# 1. Training predictions for all three models (for Q2(d) bias-variance table)
log_train_probs <- tibble(
  income    = train_set$income,
  .pred_pos = get_pos_prob(log_final_wf, train_set)
)
svm_train_probs <- tibble(
  income    = train_set$income,
  .pred_pos = get_pos_prob(svm_final_wf, train_set)
)

dnn_train_prob <- as.numeric(predict(best_dnn$model, x_train))
dnn_valid_prob <- as.numeric(predict(best_dnn$model, x_valid))
dnn_test_prob  <- as.numeric(predict(best_dnn$model, x_test))

log_train_auc <- auc_pos(train_set$income, log_train_probs$.pred_pos)
svm_train_auc <- auc_pos(train_set$income, svm_train_probs$.pred_pos)
dnn_train_auc <- auc_pos(train_set$income, dnn_train_prob)

log_valid_probs_tbl <- tibble(
  income    = valid_set$income,
  .pred_pos = get_pos_prob(log_final_wf, valid_set)
)
svm_valid_probs_tbl <- tibble(
  income    = valid_set$income,
  .pred_pos = get_pos_prob(svm_final_wf, valid_set)
)

complexity_tbl <- tibble(
  model        = c("Penalised logistic", "SVM (Linear)", "DNN (1 hidden layer)"),
  train_auc    = c(log_train_auc, svm_train_auc, dnn_train_auc),
  valid_auc    = c(log_valid_auc, svm_valid_auc, best_dnn$valid_auc),
  gap          = train_auc - valid_auc
) %>%
  arrange(desc(valid_auc))

cat("\n=== Q2(d) Training vs Validation ROC-AUC (bias-variance diagnostic) ===\n")
print(complexity_tbl)
write.csv(complexity_tbl, "reports/q2d_complexity_table.csv", row.names = FALSE)

# 2. Threshold selection on VALIDATION set (maximising F1 for >50K)
choose_threshold <- function(truth, prob) {
  d <- tibble(
    truth = factor(truth, levels = c(">50K", "<=50K")),
    prob  = prob
  )
  th_grid <- seq(0.10, 0.90, by = 0.01)
  f1_vals <- sapply(th_grid, function(th) {
    pred <- factor(ifelse(d$prob >= th, ">50K", "<=50K"),
                   levels = c(">50K", "<=50K"))
    f_meas_vec(d$truth, pred)
  })
  th_grid[which.max(f1_vals)]
}

thr_log <- choose_threshold(valid_set$income, log_valid_probs_tbl$.pred_pos)
thr_svm <- choose_threshold(valid_set$income, svm_valid_probs_tbl$.pred_pos)
thr_dnn <- choose_threshold(valid_set$income, dnn_valid_prob)

cat("\nValidation-selected F1 thresholds:\n")
cat("Penalised logistic:", thr_log, "\n")
cat("SVM               :", thr_svm, "\n")
cat("DNN               :", thr_dnn, "\n")

# 3. Held-out TEST predictions (used ONCE here)
log_test_prob <- get_pos_prob(log_final_wf, test_set)
svm_test_prob <- get_pos_prob(svm_final_wf, test_set)

# 4. Evaluate each model on the test set
eval_model_test <- function(truth, prob, threshold, model_name) {
  d <- tibble(
    truth = factor(truth, levels = c(">50K", "<=50K")),
    prob  = prob
  ) %>%
    mutate(pred = factor(ifelse(prob >= threshold, ">50K", "<=50K"),
                         levels = c(">50K", "<=50K")))
  
  tibble(
    model     = model_name,
    threshold = round(threshold, 2),
    roc_auc   = roc_auc_vec(d$truth, d$prob),
    pr_auc    = pr_auc_vec(d$truth, d$prob),
    f1        = f_meas_vec(d$truth, d$pred),
    recall    = sens_vec(d$truth, d$pred),
    precision = precision_vec(d$truth, d$pred),
    accuracy  = accuracy_vec(d$truth, d$pred)
  )
}

comparison_tbl <- bind_rows(
  eval_model_test(test_set$income, log_test_prob, thr_log, "Penalised logistic"),
  eval_model_test(test_set$income, svm_test_prob, thr_svm, "SVM (Linear)"),
  eval_model_test(test_set$income, dnn_test_prob, thr_dnn, "DNN (1 hidden layer)")
) %>%
  arrange(desc(roc_auc))

cat("\n=== Q3(b) HELD-OUT TEST SET COMPARISON ===\n")
print(comparison_tbl)
write.csv(comparison_tbl, "reports/q3b_model_comparison.csv", row.names = FALSE)

# Confusion matrices on the test set for each model
cat("\nConfusion matrix - Penalised logistic:\n")
print(conf_mat(tibble(truth = factor(test_set$income, levels = c(">50K","<=50K")),
                      pred  = factor(ifelse(log_test_prob >= thr_log, ">50K","<=50K"),
                                     levels = c(">50K","<=50K"))),
               truth = truth, estimate = pred))

cat("\nConfusion matrix - SVM (Linear):\n")
print(conf_mat(tibble(truth = factor(test_set$income, levels = c(">50K","<=50K")),
                      pred  = factor(ifelse(svm_test_prob >= thr_svm, ">50K","<=50K"),
                                     levels = c(">50K","<=50K"))),
               truth = truth, estimate = pred))

cat("\nConfusion matrix - DNN:\n")
print(conf_mat(tibble(truth = factor(test_set$income, levels = c(">50K","<=50K")),
                      pred  = factor(ifelse(dnn_test_prob >= thr_dnn, ">50K","<=50K"),
                                     levels = c(">50K","<=50K"))),
               truth = truth, estimate = pred))

# 5. Select final model by highest test ROC-AUC
best_model_name <- comparison_tbl$model[1]
cat("\nQ3(b) Selected final model by test ROC-AUC:", best_model_name, "\n")

# 6. Save all models, thresholds, predictions and tables for Script 03 & 04
saveRDS(
  list(
    log_final_wf      = log_final_wf,
    svm_final_wf      = svm_final_wf,
    best_dnn_name     = best_dnn_name,
    best_dnn_valid_auc = best_dnn$valid_auc,
    best_dnn_train_auc = best_dnn$train_auc,
    dnn_model_path    = "models/dnn_model.keras",
    rec_prepped       = rec_prepped,
    adult_recipe      = adult_recipe,
    thresholds        = list(log = thr_log, svm = thr_svm, dnn = thr_dnn),
    complexity_tbl    = complexity_tbl,
    comparison_tbl    = comparison_tbl,
    best_model_name   = best_model_name,
    test_probs        = list(log = log_test_prob, svm = svm_test_prob, dnn = dnn_test_prob),
    valid_probs       = list(log = log_valid_probs_tbl$.pred_pos,
                             svm = svm_valid_probs_tbl$.pred_pos,
                             dnn = dnn_valid_prob)
  ),
  "models/all_models.rds"
)

cat("\n=== Q2/Q3 COMPLETE: models/all_models.rds saved ===\n")