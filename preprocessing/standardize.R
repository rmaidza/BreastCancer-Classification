# Load necessary libraries
library(dplyr)

# Load the dataset
data <- read.csv("breast_cancer_dataset.csv")

# View missing values
cat("Missing values per column:\n")
print(colSums(is.na(data)))

#minmax_normalize <- function(x) { (x - min(x, na.rm = TRUE)) / (max(x, na.rm = TRUE) - min(x, na.rm = TRUE)) }

#data$Age <- minmax_normalize (data$Age)
#data$BMI <- minmax_normalize(data$BMI)
#data$Glucose <- minmax_normalize(data$Glucose)
#data$Insulin <- minmax_normalize(data$Insulin)
#data$HOMA <- minmax_normalize(data$HOMA) 
#data$Leptin <- minmax_normalize(data$Leptin)
#data$Adiponectin <- minmax_normalize(data$Adiponectin)
#data$Resistin <- minmax_normalize(data$Resistin)
#data$MCP.1 <- minmax_normalize(data$MCP.1)

standardize <- function(x) { (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE) }

data$Age <- standardize(data$Age)
data$BMI <- standardize(data$BMI)
data$Glucose <- standardize(data$Glucose)
data$Insulin <- standardize(data$Insulin)
data$HOMA <- standardize(data$HOMA) 
data$Leptin <- standardize(data$Leptin)
data$Adiponectin <- standardize(data$Adiponectin)
data$Resistin <- standardize(data$Resistin)
data$MCP.1 <- standardize(data$MCP.1)

# Save to new CSV
write.csv(data, "standardized_breast_cancer_data.csv", row.names = FALSE)

cat("Standardized data saved as 'standardized_breast_cancer_data.csv'\n")

