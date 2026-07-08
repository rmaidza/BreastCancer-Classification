# Load required library
library(dplyr)

# Load dataset
df <- read.csv("breast_cancer_dataset.csv")

cat("Original Data:\n")
print(head(df))

# Check total number of NA values
cat("\nTotal NA values in dataset:\n")
print(sum(is.na(df)))

# Check number of NA values per column
cat("\nNA values per column:\n")
print(colSums(is.na(df)))

# Convert Classification column: 2 → 1 (positive), 1 → 0 (negative)

df$Classification <- as.numeric(as.character(df$Classification))
df$Classification <- as.integer(df$Classification == 2)

# List of columns to normalize (exclude target column)
columns_to_normalize <- c("Age", "BMI", "Glucose", "Insulin", "HOMA", 
                          "Leptin", "Adiponectin", "Resistin", "MCP.1")

# Ensure selected columns exist in the dataframe
missing_cols <- setdiff(columns_to_normalize, colnames(df))
if (length(missing_cols) > 0) {
  stop(paste("These columns are missing in the dataset:", paste(missing_cols, collapse = ", ")))
}

# Apply Min-Max normalization to each selected column
df[columns_to_normalize] <- lapply(df[columns_to_normalize], function(x) {
  if (is.numeric(x)) {
    (x - min(x, na.rm = TRUE)) / (max(x, na.rm = TRUE) - min(x, na.rm = TRUE))
  } else {
    warning("Non-numeric column encountered in normalization.")
    x
  }
})

# Save preprocessed data to a new CSV
write.csv(df, "preprocessed_cancer_dataset.csv", row.names = FALSE)
cat("\nPreprocessing complete. File saved as 'preprocessed_cancer_dataset.csv'\n")

