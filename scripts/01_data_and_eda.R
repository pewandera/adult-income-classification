# ============================================================
# scripts/01_data_and_eda.R
# Covers: Q1(a) Problem formulation
#         Q1(b) Data description
#         Q1(c) Exploratory data analysis
#         Q1(d) Preprocessing and split (learned on training only)
# ============================================================

# ---- Chunk A: Packages, Q1(a) and Q1(b) data loading ----

library(tidymodels)
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(skimr)
library(visdat)
library(corrplot)
library(janitor)

set.seed(42)  # Reproducibility for every random step below

# ------------------------------------------------------------
# Q1(a) PROBLEM FORMULATION
# ------------------------------------------------------------
# Objective : Predict whether an individual's annual income exceeds 50K USD.
# Response  : income (binary factor: "<=50K" vs ">50K").
# Predictors: age, workclass, education_num, marital_status, occupation,
#             relationship, race, sex, capital_gain, capital_loss,
#             hours_per_week, native_country.
# Task      : Supervised binary classification.
# Aim       : Prediction, not causal inference. Coefficients and importance
#             scores are predictive associations, not causal effects.
# RQs       :
#   RQ1 Which model (penalised logistic regression, SVM, DNN) generalises best?
#   RQ2 Which predictors drive the predictions?
#   RQ3 Can the final model be deployed as an interactive Shiny app?
#   RQ4 What are the limitations, assumptions and biases?

# ------------------------------------------------------------
# Q1(b) DATA DESCRIPTION AND LOADING
# ------------------------------------------------------------
# Source: UCI Machine Learning Repository — Adult (Census Income), 1996.
# URL   : https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
# The file has no header row; "?" denotes missing values.

adult_url <- paste0(
  "https://archive.ics.uci.edu/ml/machine-learning-databases/",
  "adult/adult.data"
)

adult_cols <- c(
  "age", "workclass", "fnlwgt", "education", "education_num",
  "marital_status", "occupation", "relationship", "race", "sex",
  "capital_gain", "capital_loss", "hours_per_week", "native_country",
  "income"
)

# Download once into data/ if not already present locally
local_file <- "data/adult.data"
if (!file.exists(local_file)) {
  download.file(adult_url, destfile = local_file, mode = "wb")
}

adult_raw <- read_csv(
  local_file,
  col_names = adult_cols,
  na = c("?", " ?", ""),
  trim_ws = TRUE,
  show_col_types = FALSE
)

# Clean response and types
adult_raw <- adult_raw %>%
  mutate(income = factor(trimws(income), levels = c("<=50K", ">50K")))

# Drop fnlwgt (survey weight, not a predictor) and education
# (redundant with education_num)
adult <- adult_raw %>%
  select(-fnlwgt, -education) %>%
  mutate(across(where(is.character), as.factor))

cat("=== Q1(b) Data description ===\n")
cat("Observations:", nrow(adult), "\n")
cat("Predictors (excluding response):", ncol(adult) - 1, "\n")
cat("Variable types:\n")
glimpse(adult)
cat("\nMissing values per variable:\n")
print(colSums(is.na(adult)))
cat("\nSummary:\n")
print(skim(adult))

# ---- Chunk B: Q1(c) Exploratory data analysis ----

# 1. Missing-value pattern
p_miss <- vis_miss(adult) +
  labs(title = "Q1(c): Missing-value pattern")
print(p_miss)
ggsave("reports/q1c_missing.png", p_miss, width = 8, height = 5)

# Missing counts table
miss_tbl <- adult %>%
  summarise(across(everything(), ~ sum(is.na(.)))) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "n_missing") %>%
  mutate(pct = round(100 * n_missing / nrow(adult), 2)) %>%
  arrange(desc(n_missing))
print(miss_tbl)

# 2. Class balance
class_balance <- adult %>%
  count(income) %>%
  mutate(pct = round(100 * n / sum(n), 2))
print(class_balance)

p_balance <- ggplot(class_balance, aes(income, n, fill = income)) +
  geom_col() +
  geom_text(aes(label = paste0(n, " (", pct, "%)")), vjust = -0.3) +
  labs(title = "Q1(c): Class balance of income", x = NULL, y = "Count") +
  theme_minimal()
print(p_balance)
ggsave("reports/q1c_class_balance.png", p_balance, width = 6, height = 4)

# 3. Numeric distributions
num_vars <- adult %>% select(where(is.numeric)) %>% names()

p_hist <- adult %>%
  select(all_of(num_vars)) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "value") %>%
  ggplot(aes(value)) +
  geom_histogram(bins = 40, fill = "steelblue", colour = "white") +
  facet_wrap(~ variable, scales = "free") +
  labs(title = "Q1(c): Distributions of numeric predictors") +
  theme_minimal()
print(p_hist)
ggsave("reports/q1c_numeric_hist.png", p_hist, width = 9, height = 6)

# 4. Boxplots by income
p_box <- adult %>%
  select(income, all_of(num_vars)) %>%
  pivot_longer(-income, names_to = "variable", values_to = "value") %>%
  ggplot(aes(income, value, fill = income)) +
  geom_boxplot(outlier.alpha = 0.2) +
  facet_wrap(~ variable, scales = "free_y") +
  labs(title = "Q1(c): Numeric predictors by income class") +
  theme_minimal()
print(p_box)
ggsave("reports/q1c_boxplots_by_income.png", p_box, width = 9, height = 6)

# 5. Categorical frequencies
cat_vars <- adult %>% select(where(is.factor), -income) %>% names()

p_cat <- adult %>%
  select(all_of(cat_vars)) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "level") %>%
  count(variable, level) %>%
  ggplot(aes(reorder(level, n), n)) +
  geom_col(fill = "darkorange") +
  coord_flip() +
  facet_wrap(~ variable, scales = "free_y") +
  labs(title = "Q1(c): Frequency of categorical levels", x = NULL, y = "Count") +
  theme_minimal()
print(p_cat)
ggsave("reports/q1c_categorical_freq.png", p_cat, width = 9, height = 7)

# 6. Income proportion by selected categorical predictors
p_prop <- adult %>%
  select(income, workclass, marital_status, occupation, sex) %>%
  pivot_longer(-income, names_to = "variable", values_to = "level") %>%
  count(variable, level, income) %>%
  group_by(variable, level) %>%
  mutate(prop = n / sum(n)) %>%
  ggplot(aes(level, prop, fill = income)) +
  geom_col(position = "fill") +
  coord_flip() +
  facet_wrap(~ variable, scales = "free_y") +
  labs(title = "Q1(c): Income proportion by categorical predictor",
       y = "Proportion", x = NULL) +
  theme_minimal()
print(p_prop)
ggsave("reports/q1c_income_proportion_by_cat.png", p_prop, width = 9, height = 7)

# 7. Correlation among numeric predictors
cor_mat <- adult %>%
  select(all_of(num_vars)) %>%
  cor(use = "pairwise.complete.obs")

png("reports/q1c_correlation.png", width = 700, height = 700)
corrplot(cor_mat, method = "color", type = "upper", tl.cex = 0.8,
         title = "Q1(c): Correlation matrix of numeric predictors")
dev.off()


# ---- Chunk C: Q1(d) Split, recipe and save ----

# 60% train / 20% validation / 20% test, stratified on income.
split_obj <- initial_validation_split(
  adult,
  prop = c(0.6, 0.2),
  strata = income
)

train_set <- training(split_obj)    # 60% of original
valid_set <- validation(split_obj)  # 20% of original
test_set  <- testing(split_obj)     # 20% of original

cat("\n=== Q1(d) Split sizes ===\n")
cat("Train     :", nrow(train_set), "\n")
cat("Validation:", nrow(valid_set), "\n")
cat("Test      :", nrow(test_set), "\n")

# Outlier assessment on TRAINING data only (IQR rule)
iqr_outliers <- train_set %>%
  select(where(is.numeric)) %>%
  summarise(across(everything(), ~ {
    q <- quantile(.x, c(0.25, 0.75), na.rm = TRUE)
    iqr <- q[2] - q[1]
    sum(.x < q[1] - 1.5 * iqr | .x > q[2] + 1.5 * iqr, na.rm = TRUE)
  })) %>%
  pivot_longer(everything(), names_to = "variable", values_to = "n_outliers")
cat("\nIQR outlier counts (training set):\n")
print(iqr_outliers)

# Recipe: impute, handle novel levels, log-transform skewed capital variables,
# scale numeric predictors, one-hot encode categorical predictors, drop zero-variance
adult_recipe <- recipe(income ~ ., data = train_set) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_log(capital_gain, capital_loss, offset = 1) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_zv(all_predictors())

rec_prepped <- prep(adult_recipe, training = train_set)

cat("\nBaked training data dimensions (after preprocessing):\n")
print(dim(juice(rec_prepped)))
glimpse(juice(rec_prepped))

# Save splits and prepped recipe for Script 02
saveRDS(
  list(
    train = train_set,
    valid = valid_set,
    test = test_set,
    recipe = adult_recipe,
    rec_prepped = rec_prepped
  ),
  "data/splits_and_recipe.rds"
)

cat("\n=== Q1 COMPLETE: data/splits_and_recipe.rds saved ===\n")