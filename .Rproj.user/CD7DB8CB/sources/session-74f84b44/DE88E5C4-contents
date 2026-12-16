# ============================================================
# scripts/00_install_packages.R
# Purpose : Install all R packages and Python/Keras backend
#           required by the Adult Income project.
# Run ONCE from a fresh R installation; safe to re-run.
# ============================================================

# Silence noisy TensorFlow C++ startup logs
Sys.setenv(TF_CPP_MIN_LOG_LEVEL = "2")

# ------------------------------------------------------------
# 1. Required R packages
# ------------------------------------------------------------
pkgs <- c(
  "tidymodels", "themis", "skimr", "visdat", "corrplot",
  "ggplot2", "dplyr", "tidyr", "readr", "janitor",
  "keras3", "tensorflow", "reticulate", "shiny", "shinythemes"
)

to_install <- setdiff(pkgs, rownames(installed.packages()))
if (length(to_install) > 0) {
  install.packages(to_install)
}

# ------------------------------------------------------------
# 2. Keras / TensorFlow Python backend
# ------------------------------------------------------------
# keras3 requires Python >=3.9,<=3.11. If reticulate already
# provides a suitable Python/Keras backend (installed earlier),
# this block will be skipped automatically.
if (!reticulate::py_module_available("keras") ||
    !reticulate::py_module_available("tensorflow")) {
  keras3::install_keras()
}

# ------------------------------------------------------------
# 3. Verify installation
# ------------------------------------------------------------
cat("=============================================\n")
cat("Package installation check\n")
cat("=============================================\n")
cat("tidymodels :", as.character(packageVersion("tidymodels")), "\n")
cat("keras3     :", as.character(packageVersion("keras3")), "\n")
cat("shiny      :", as.character(packageVersion("shiny")), "\n")
cat("reticulate :", as.character(packageVersion("reticulate")), "\n")
cat("Keras module available      :",
    reticulate::py_module_available("keras"), "\n")
cat("TensorFlow module available :",
    reticulate::py_module_available("tensorflow"), "\n")

# ------------------------------------------------------------
# 4. Save session info for the report appendix (Q6)
# ------------------------------------------------------------
if (!dir.exists("reports")) dir.create("reports")

sink("reports/session_info.txt")
sessionInfo()
cat("\nKeras module available:",
    reticulate::py_module_available("keras"), "\n")
cat("TensorFlow module available:",
    reticulate::py_module_available("tensorflow"), "\n")
cat("\nPython config:\n")
print(reticulate::py_config())
sink()

cat("\nSetup complete. Session info saved to reports/session_info.txt\n")