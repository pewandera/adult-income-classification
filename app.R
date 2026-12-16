# ============================================================
# app/app.R
# Q5(b) Shiny app: single observation + batch CSV upload
# Q5(c) Works on observations not used in model fitting
#       Batch mode cleans messy datasets and computes full metrics
#       when the label column is present.
# Run from the project root:  shiny::runApp("app/app.R")
# ============================================================

library(shiny)
library(tidymodels)
library(keras3)
library(dplyr)
library(readr)

# ------------------------------------------------------------
# 1. Locate project root and load the saved model bundle (Q5(a))
# ------------------------------------------------------------
find_root <- function() {
  for (cand in c(".", "..", "../..")) {
    if (file.exists(file.path(cand, "models", "model_bundle.rds"))) return(cand)
  }
  stop("Cannot find models/model_bundle.rds. Run scripts 01-04 first.")
}

root        <- find_root()
bundle_path <- file.path(root, "models", "model_bundle.rds")
dnn_path    <- file.path(root, "models", "dnn_model.keras")

cat("Project root detected at:", normalizePath(root), "\n")
cat("Bundle path             :", normalizePath(bundle_path), "\n")

bundle    <- readRDS(bundle_path)
dnn_model <- load_model(dnn_path)

lvls <- bundle$categorical_levels
rng  <- bundle$numeric_ranges

required_cols <- c(
  "age", "workclass", "education_num", "marital_status", "occupation",
  "relationship", "race", "sex", "capital_gain", "capital_loss",
  "hours_per_week", "native_country"
)

# Documented UCI Adult column names (for header-less adult.data)
uci_names <- c(
  "age", "workclass", "fnlwgt", "education", "education_num",
  "marital_status", "occupation", "relationship", "race", "sex",
  "capital_gain", "capital_loss", "hours_per_week", "native_country",
  "income"
)

# ------------------------------------------------------------
# 2. Dataset-level cleaning helpers
# ------------------------------------------------------------

# Normalise column names: lowercase, hyphens/spaces -> underscore, trim
normalise_names <- function(nms) {
  nms <- tolower(trimws(nms))
  nms <- gsub("[-[:space:]]+", "_", nms)
  nms <- gsub("_+", "_", nms)
  nms
}

# Read the uploaded file and produce a clean data.frame containing
# exactly required_cols (+ optional income/class label).
clean_uploaded <- function(path, has_header = TRUE, source = c("csv", "auto")) {
  source <- match.arg(source)
  
  df <- if (!has_header) {
    read_csv(
      path,
      col_names = uci_names,
      na = c("?", " ?", "", "NA", "N/A"),
      trim_ws = TRUE,
      show_col_types = FALSE
    )
  } else {
    read_csv(
      path,
      na = c("?", " ?", "", "NA", "N/A"),
      trim_ws = TRUE,
      show_col_types = FALSE
    )
  }
  
  # Normalise column names so hyphen and underscore versions both work
  names(df) <- normalise_names(names(df))
  
  # Drop columns that are known to be irrelevant/redundant
  drop_if <- intersect(names(df), c("fnlwgt", "education"))
  df <- df[, setdiff(names(df), drop_if), drop = FALSE]
  
  # Accept either "income" or "class" as the label column
  if (!"income" %in% names(df) && "class" %in% names(df)) {
    df$income <- df$class
    df$class  <- NULL
  }
  
  # Clean the label column if present: strip periods and whitespace
  if ("income" %in% names(df)) {
    df$income <- gsub("\\.$", "", trimws(as.character(df$income)))
  }
  
  # Check required columns are present
  missing_cols <- setdiff(required_cols, names(df))
  if (length(missing_cols) > 0) {
    stop(paste("Missing required column(s):",
               paste(missing_cols, collapse = ", ")))
  }
  
  # Coerce numeric columns to numeric (non-numeric -> NA, imputed by recipe)
  num_cols <- c("age", "education_num", "capital_gain",
                "capital_loss", "hours_per_week")
  for (col in intersect(num_cols, names(df))) {
    df[[col]] <- suppressWarnings(as.numeric(df[[col]]))
  }
  
  # Coerce categorical columns to character (recipe will factor them)
  cat_cols <- c("workclass", "marital_status", "occupation",
                "relationship", "race", "sex", "native_country")
  for (col in intersect(cat_cols, names(df))) {
    df[[col]] <- as.character(df[[col]])
  }
  
  # Keep only what the model needs (plus label if present)
  keep <- c(required_cols, intersect("income", names(df)))
  df <- df[, keep, drop = FALSE]
  
  df
}

# Prediction helper: raw data.frame -> probability >50K
predict_dnn <- function(new_data) {
  new_data <- as.data.frame(new_data)
  
  char_cols <- vapply(new_data, is.character, logical(1))
  if (any(char_cols)) {
    new_data[char_cols] <- lapply(new_data[char_cols], as.factor)
  }
  if (!"income" %in% names(new_data)) {
    new_data$income <- factor("<=50K", levels = c("<=50K", ">50K"))
  }
  
  baked <- bake(bundle$recipe, new_data = new_data) |>
    select(-income) |>
    as.matrix()
  as.numeric(predict(dnn_model, baked))
}

# Full metrics suite when the label column is present
compute_metrics <- function(truth, prob, threshold) {
  d <- tibble(
    truth = factor(truth, levels = c(">50K", "<=50K")),
    prob  = prob
  ) %>%
    mutate(pred = factor(ifelse(prob >= threshold, ">50K", "<=50K"),
                         levels = c(">50K", "<=50K")))
  
  tibble(
    n                  = nrow(d),
    accuracy           = accuracy_vec(d$truth, d$pred),
    balanced_accuracy  = bal_accuracy_vec(d$truth, d$pred),
    roc_auc            = roc_auc_vec(d$truth, d$prob),
    pr_auc             = pr_auc_vec(d$truth, d$prob),
    f1                 = f_meas_vec(d$truth, d$pred),
    recall_sensitivity = sens_vec(d$truth, d$pred),
    specificity        = spec_vec(d$truth, d$pred),
    precision          = precision_vec(d$truth, d$pred)
  )
}

confusion_df <- function(truth, pred) {
  as.data.frame.matrix(table(Predicted = pred, Truth = truth))
}

# ------------------------------------------------------------
# 3. UI — three tabs
# ------------------------------------------------------------
ui <- fluidPage(
  titlePanel("Adult Income Prediction System"),
  
  h4("Predict whether an individual's annual income exceeds 50K USD."),
  p("Final model: Deep Neural Network (1 hidden layer, 64 ReLU units, 20% dropout), trained in R with keras3."),
  p(paste0("Decision threshold (selected on validation to maximise F1): ",
           round(bundle$threshold, 2))),
  
  tabsetPanel(
    id = "mode",
    
    # ---------- Tab 1: Single observation ----------
    tabPanel(
      "Single observation",
      sidebarLayout(
        sidebarPanel(
          numericInput("age", "Age", value = 35, min = rng$age[1], max = rng$age[2]),
          selectInput("workclass", "Workclass", choices = lvls$workclass),
          numericInput("education_num", "Education (numeric, 1-16)", value = 13,
                       min = rng$education_num[1], max = rng$education_num[2]),
          selectInput("marital_status", "Marital status", choices = lvls$marital_status),
          selectInput("occupation", "Occupation", choices = lvls$occupation),
          selectInput("relationship", "Relationship", choices = lvls$relationship),
          selectInput("race", "Race", choices = lvls$race),
          selectInput("sex", "Sex", choices = lvls$sex),
          numericInput("capital_gain", "Capital gain", value = 0,
                       min = rng$capital_gain[1], max = rng$capital_gain[2]),
          numericInput("capital_loss", "Capital loss", value = 0,
                       min = rng$capital_loss[1], max = rng$capital_loss[2]),
          numericInput("hours_per_week", "Hours per week", value = 40,
                       min = rng$hours_per_week[1], max = rng$hours_per_week[2]),
          selectInput("native_country", "Native country", choices = lvls$native_country),
          actionButton("predict", "Predict", class = "btn-primary")
        ),
        mainPanel(
          h3("Prediction result"),
          verbatimTextOutput("result"),
          hr(),
          h4("Model information"),
          verbatimTextOutput("model_info")
        )
      )
    ),
    
    # ---------- Tab 2: Batch upload ----------
    tabPanel(
      "Batch upload (CSV)",
      h4("Upload a CSV of new observations"),
      p("Required columns (case-insensitive; hyphens and spaces are converted to underscores):"),
      tags$code(paste(required_cols, collapse = ", ")),
      p("Optional label column: 'income' or 'class' with values <=50K / >50K.",
        "Trailing periods (as in UCI adult.test) are stripped automatically."),
      p("Extra columns such as 'fnlwgt' and 'education' are dropped automatically."),
      
      checkboxInput("no_header", "File has no header (use UCI Adult column names)",
                    value = FALSE),
      
      fileInput("csv_file", "Choose CSV file",
                accept = c(".csv", "text/csv"),
                buttonLabel = "Browse",
                placeholder = "No file selected"),
      
      actionButton("run_batch", "Clean + predict uploaded data", class = "btn-primary"),
      downloadButton("download_template", "Download sample CSV (20 unseen rows)"),
      br(), br(),
      
      h4("What you get"),
      uiOutput("batch_mode_notice"),
      
      h4("Summary"),
      verbatimTextOutput("batch_summary"),
      
      conditionalPanel(
        condition = "output.has_labels == true",
        h4("Evaluation metrics (labels provided in the uploaded file)"),
        tableOutput("metrics_tbl"),
        h4("Confusion matrix (rows = Predicted, columns = Truth)"),
        tableOutput("cm_tbl")
      ),
      
      h4("Preview (first 100 rows)"),
      tableOutput("batch_preview"),
      
      h4("Download"),
      downloadButton("download_preds", "Download predictions CSV")
    )
  )
)

# ------------------------------------------------------------
# 4. Server
# ------------------------------------------------------------
server <- function(input, output, session) {
  
  output$model_info <- renderText({
    paste0(
      "Final model          : ", bundle$model_type, "\n",
      "Decision threshold   : ", round(bundle$threshold, 2), "\n",
      "Preprocessing        : impute median/mode; log(capital_gain + 1, capital_loss + 1); ",
      "normalise numeric; one-hot categorical; remove zero-variance columns\n",
      "Validation ROC-AUC   : 0.9091\n",
      "Test ROC-AUC         : 0.907\n",
      "Note                 : predictions are predictive associations, not causal effects."
    )
  })
  
  # ---------- Single observation ----------
  observeEvent(input$predict, {
    new_data <- tibble(
      age            = input$age,
      workclass      = factor(input$workclass,      levels = lvls$workclass),
      education_num  = input$education_num,
      marital_status = factor(input$marital_status, levels = lvls$marital_status),
      occupation     = factor(input$occupation,     levels = lvls$occupation),
      relationship   = factor(input$relationship,   levels = lvls$relationship),
      race           = factor(input$race,           levels = lvls$race),
      sex            = factor(input$sex,            levels = lvls$sex),
      capital_gain   = input$capital_gain,
      capital_loss   = input$capital_loss,
      hours_per_week = input$hours_per_week,
      native_country = factor(input$native_country, levels = lvls$native_country)
    )
    prob <- tryCatch(predict_dnn(new_data),
                     error = function(e) NA_real_)
    if (is.na(prob)) {
      output$result <- renderText("Prediction failed: please check the inputs.")
    } else {
      pred <- ifelse(prob >= bundle$threshold, ">50K", "<=50K")
      output$result <- renderText({
        paste0(
          "Predicted class            : ", pred, "\n",
          "Probability of income >50K : ", round(prob, 3), "\n",
          "Threshold applied          : ", round(bundle$threshold, 2), "\n",
          "Note: probabilities are predictive associations, not causal effects."
        )
      })
    }
  })
  
  # ---------- Batch upload ----------
  batch_preds <- reactiveVal(NULL)
  has_labels  <- reactiveVal(FALSE)
  metrics_val <- reactiveVal(NULL)
  cm_val      <- reactiveVal(NULL)
  
  output$has_labels <- reactive({ has_labels() })
  outputOptions(output, "has_labels", suspendWhenHidden = FALSE)
  
  output$batch_mode_notice <- renderUI({
    if (is.null(batch_preds())) {
      return(tags$p(em("Upload a CSV and click 'Clean + predict uploaded data'.")))
    }
    if (has_labels()) {
      tags$div(
        style = "padding:8px;background:#e8f4ea;border-left:4px solid #2e7d32;",
        strong("Labels detected: "),
        "you receive predictions, full evaluation metrics, and a confusion matrix."
      )
    } else {
      tags$div(
        style = "padding:8px;background:#fff6e5;border-left:4px solid #e69500;",
        strong("No label column detected: "),
        "you receive predicted probability, predicted class, and threshold only.",
        " Add an 'income' or 'class' column with <=50K / >50K to get metrics."
      )
    }
  })
  
  observeEvent(input$run_batch, {
    req(input$csv_file)
    
    df <- tryCatch(
      clean_uploaded(input$csv_file$datapath,
                     has_header = !isTRUE(input$no_header)),
      error = function(e) {
        showNotification(paste("Could not clean CSV:", conditionMessage(e)),
                         type = "error", duration = 12)
        NULL
      }
    )
    req(df)
    
    probs <- tryCatch(
      withProgress(message = "Scoring uploaded data...", value = 0.3, {
        predict_dnn(df)
      }),
      error = function(e) {
        showNotification(paste("Prediction error:", conditionMessage(e)),
                         type = "error", duration = 12)
        NULL
      }
    )
    req(probs)
    
    out <- df
    out$predicted_prob_gt50K <- round(probs, 4)
    out$predicted_class      <- ifelse(probs >= bundle$threshold, ">50K", "<=50K")
    out$threshold_used       <- round(bundle$threshold, 2)
    
    if ("income" %in% names(df)) {
      out$actual_class <- as.character(df$income)
      out$correct      <- ifelse(out$actual_class == out$predicted_class, "Yes", "No")
      
      # Compute metrics only on rows with a valid label
      valid_rows <- which(out$actual_class %in% c("<=50K", ">50K"))
      if (length(valid_rows) > 0) {
        m <- compute_metrics(out$actual_class[valid_rows],
                             out$predicted_prob_gt50K[valid_rows],
                             bundle$threshold)
        metrics_val(m)
        cm_val(confusion_df(
          factor(out$actual_class[valid_rows], levels = c(">50K", "<=50K")),
          factor(out$predicted_class[valid_rows], levels = c(">50K", "<=50K"))
        ))
        has_labels(TRUE)
      } else {
        metrics_val(NULL); cm_val(NULL); has_labels(FALSE)
      }
    } else {
      metrics_val(NULL); cm_val(NULL); has_labels(FALSE)
    }
    
    batch_preds(out)
  })
  
  output$batch_summary <- renderText({
    d <- batch_preds()
    if (is.null(d)) return("No file uploaded yet.")
    n <- nrow(d)
    n_pos <- sum(d$predicted_class == ">50K")
    n_neg <- sum(d$predicted_class == "<=50K")
    txt <- paste0(
      "Rows scored           : ", n, "\n",
      "Predicted >50K        : ", n_pos, " (", round(100 * n_pos / n, 1), "%)\n",
      "Predicted <=50K       : ", n_neg, " (", round(100 * n_neg / n, 1), "%)\n",
      "Threshold used        : ", bundle$threshold, "\n"
    )
    if (has_labels()) {
      txt <- paste0(txt, "\nMetrics provided below (labels were present).\n")
    } else {
      txt <- paste0(txt, "\nPredictions only (no label column in uploaded file).\n")
    }
    txt
  })
  
  output$metrics_tbl <- renderTable({
    m <- metrics_val()
    req(m)
    data.frame(
      Metric = c("N (rows with labels)", "Accuracy", "Balanced accuracy",
                 "ROC-AUC", "PR-AUC", "F1 (positive = >50K)",
                 "Recall / Sensitivity", "Specificity", "Precision"),
      Value  = c(m$n,
                 round(m$accuracy, 4),
                 round(m$balanced_accuracy, 4),
                 round(m$roc_auc, 4),
                 round(m$pr_auc, 4),
                 round(m$f1, 4),
                 round(m$recall_sensitivity, 4),
                 round(m$specificity, 4),
                 round(m$precision, 4))
    )
  }, striped = TRUE, bordered = TRUE)
  
  output$cm_tbl <- renderTable({
    cm <- cm_val()
    req(cm)
    cm
  }, rownames = TRUE, striped = TRUE, bordered = TRUE)
  
  output$batch_preview <- renderTable({
    d <- batch_preds()
    req(d)
    head(d, 100)
  }, striped = TRUE, bordered = TRUE)
  
  output$download_preds <- downloadHandler(
    filename = function() paste0("adult_income_predictions_", Sys.Date(), ".csv"),
    content = function(file) {
      d <- batch_preds(); req(d)
      write_csv(d, file)
    }
  )
  
  output$download_template <- downloadHandler(
    filename = function() "adult_income_sample_20_rows.csv",
    content = function(file) {
      splits_path <- file.path(root, "data", "splits_and_recipe.rds")
      if (file.exists(splits_path)) {
        sp <- readRDS(splits_path)
        # Include the true labels so the user gets metrics immediately
        sample_df <- sp$test[1:20, c(required_cols, "income")]
      } else {
        sample_df <- data.frame(
          age = 35, workclass = "Private", education_num = 13,
          marital_status = "Never-married", occupation = "Prof-specialty",
          relationship = "Not-in-family", race = "White", sex = "Male",
          capital_gain = 0, capital_loss = 0, hours_per_week = 40,
          native_country = "United-States", income = "<=50K"
        )
      }
      write_csv(sample_df, file)
    }
  )
}

shinyApp(ui, server)