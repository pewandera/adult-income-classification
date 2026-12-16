# Save the dataset used in the project to CSV files in data/

library(readr)
library(dplyr)

# ------------------------------------------------------------------
# 1. Recreate / get the cleaned dataset (adult)
#    If 'adult' is already in your Environment, this is skipped.
# ------------------------------------------------------------------
if (!exists("adult")) {
  adult_cols <- c(
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
  )
  
  adult_raw <- read_csv(
    "data/adult.data",
    col_names = adult_cols,
    na = c("?", " ?", ""),
    trim_ws = TRUE,
    show_col_types = FALSE
  )
  
  adult_raw <- adult_raw %>%
    mutate(income = factor(trimws(income), levels = c("<=50K", ">50K")))
  
  adult <- adult_raw %>%
    select(-fnlwgt, -education) %>%
    mutate(across(where(is.character), as.factor))
}

# Save the full cleaned dataset (32,561 rows, 13 columns)
write_csv(adult, "data/adult_clean.csv")
cat("Saved data/adult_clean.csv\n")

# ------------------------------------------------------------------
# 2. Save the train / validation / test splits separately
#    (These are the exact splits used for modelling)
# ------------------------------------------------------------------
splits <- readRDS("data/splits_and_recipe.rds")

write_csv(splits$train, "data/adult_train.csv")
write_csv(splits$valid, "data/adult_validation.csv")
write_csv(splits$test,  "data/adult_test.csv")

cat("Saved data/adult_train.csv\n")
cat("Saved data/adult_validation.csv\n")
cat("Saved data/adult_test.csv\n")

# ------------------------------------------------------------------
# 3. Save a small 5-row test CSV for quick Shiny app testing
# ------------------------------------------------------------------
write_csv(splits$test[1:5, ], "data/adult_test_first5.csv")
cat("Saved data/adult_test_first5.csv\n")

# Check the files exist
list.files("data", pattern = "\\.csv$")