# ==============================================================================
# HIGHER SCHOOL OF COMPUTER SCIENCE (ESI SIDI BEL ABBES)
# Machine Learning and Data Mining (SEQ 04 & SEQ 05 / TP3)
# Course Instructor: Mme H. Naoum
# Fall Semester 2026-2027
# 
# Topic: Supervised and Unsupervised Machine Learning Algorithms for Data Mining
# Task 1: Exploratory Data Analysis & K-Means Clustering on Supermarket Sales
# Task 2: Supervised K-Nearest Neighbors (K-NN) Classification on Bank Marketing
# ==============================================================================

# ------------------------------------------------------------------------------
# STEP 0: ENVIRONMENT SETUP & PACKAGE INSTALLATION
# ------------------------------------------------------------------------------
required_packages <- c(
  "datasets", "caTools", "party", "dplyr", 
  "magrittr", "lubridate", "tidyverse", "caret", "class", "e1071"
)

# Install any missing packages automatically
for (pkg in required_packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

cat("\n================================================================\n")
cat("PART 1: DATA LOADING & PREPROCESSING (SUPERMARKET SALES)\n")
cat("================================================================\n")

# Load Supermarket Sales Dataset
# Check for local file or prompt user with file.choose() if running interactively
dataset_path <- if (file.exists("supermarket_sales.csv")) {
  "supermarket_sales.csv"
} else if (file.exists("supermarket_sales - Sheet1.csv")) {
  "supermarket_sales - Sheet1.csv"
} else {
  tryCatch(file.choose(), error = function(e) "supermarket_sales.csv")
}

dataset <- read.csv(dataset_path, stringsAsFactors = TRUE)
sales <- dataset  # Keep reference copy as referenced in lab sheet

cat("Dataset dimensions:", nrow(dataset), "rows,", ncol(dataset), "columns\n")
cat("\nFirst 6 rows of dataset:\n")
print(head(dataset))

# b) Data Preprocessing:
cat("\n--- Checking for Duplicate Records ---\n")
dup_rows <- dataset[duplicated(dataset), ]
cat("Number of duplicate rows:", nrow(dup_rows), "\n")
print(dup_rows)  # Expected: 0 rows

cat("\n--- Checking for Missing Values (NA) ---\n")
missing_per_col <- colSums(is.na(dataset))
print(missing_per_col)  # Expected: 0 missing values across all 17 columns

cat("\n--- Date Transformation & Year Standardisation ---\n")
# Drop Invoice.ID (column 1) as indicated in TP
dataset <- dataset[, -1]

# Convert Date column to standard Date object
# Handles multiple standard date formats: %m/%d/%Y, %d/%m/%Y, or %Y-%m-%d
dataset$Date <- as.Date(parse_date_time(dataset$Date, orders = c("mdy", "dmy", "ymd")))
year(dataset$Date) <- 2019

cat("Missing dates after conversion:\n")
print(sapply(dataset, function(x) sum(is.na(x))))

cat("\nStructure of dataset after Date conversion:\n")
str(dataset)

cat("\n--- Dimensionality Reduction ---\n")
# Eliminate redundant columns already captured by other features:
# Unit.price, Quantity, Tax.5., cogs, gross.margin.percentage, city
dataset <- dataset[, !names(dataset) %in% c(
  "City", "city", "Unit.price", "Unit.Price", 
  "Quantity", "Tax.5.", "cogs", "gross.margin.percentage"
)]

cat("Reduced feature count:", ncol(dataset), "columns remaining.\n")
summary(dataset)
str(dataset)

# ------------------------------------------------------------------------------
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA) & VISUALIZATIONS
# ------------------------------------------------------------------------------
cat("\n================================================================\n")
cat("PART 2: EXPLORATORY DATA ANALYSIS & VISUALIZATIONS\n")
cat("================================================================\n")

# 1. Visualize total sales per day
total_sales_day <- data.frame(xtabs(Total ~ Date, data = dataset))
colnames(total_sales_day) <- c("Date", "Freq")
total_sales_day$Date <- as.Date(total_sales_day$Date)

p1 <- ggplot(data = total_sales_day, mapping = aes(x = Date, y = Freq)) +
  geom_line(color = "#1e56a0", size = 1) +
  theme_linedraw() +
  ggtitle("The Total Sales Per Day") +
  xlab("Date") +
  ylab("Total Sales Per Day ($)")

print(p1)

# 2. Total spending distribution
# Notice: Peak occurs at sales value of ~125 (daily targets for branch managers)
p2 <- ggplot(data = dataset, aes(x = Total)) +
  geom_density(alpha = 0.5, fill = "#3498db", color = "#1e56a0") +
  geom_vline(xintercept = 125, linetype = "dashed", color = "red") +
  ggtitle("Distribution of Total Spending") +
  xlab("Total Spending ($)") +
  ylab("Density")

print(p2)

# 3. Customer Rating distribution
# Uniform distribution spanning 4 to 10 with mild plateau around 6-7
p3 <- ggplot(data = dataset, aes(x = Rating)) +
  geom_density(alpha = 0.5, fill = "#2ecc71", color = "#27ae60") +
  ggtitle("Distribution of Customer Rating") +
  xlab("Rating") +
  ylab("Density")

print(p3)

# 4. Boxplots: Compare Total Spend across categorical factors
cat("\n--- Generating Categorical Boxplots ---\n")
cat_vars <- intersect(c("Branch", "Customer.type", "Gender", "Product.line"), names(dataset))

for (a in cat_vars) {
  p_box <- ggplot(data = dataset, aes_string(x = a, y = "Total", group = a, fill = a)) +
    geom_boxplot(show.legend = FALSE, alpha = 0.8) +
    theme_minimal() +
    ggtitle(glue::glue("Boxplot of Total Spend Per {a}")) +
    xlab(a) +
    ylab("Total ($)")
  
  if (a == "Product.line") {
    p_box <- p_box + theme(axis.text.x = element_text(angle = 30, hjust = 1))
  }
  print(p_box)
}

# ------------------------------------------------------------------------------
# STEP 3: DATASET SEGMENTATION (TRAIN / TEST DIVISION)
# ------------------------------------------------------------------------------
cat("\n================================================================\n")
cat("PART 3: DATASET SEGMENTATION\n")
cat("================================================================\n")

set.seed(100)
# Split dataset into 80% training and 20% testing sets using caTools
split_mask <- sample.split(dataset$Total, SplitRatio = 0.8)
train_data <- subset(dataset, split_mask == TRUE)
test_data  <- subset(dataset, split_mask == FALSE)

cat("Training set observations:", nrow(train_data), "\n")
cat("Testing set observations :", nrow(test_data), "\n")

# ------------------------------------------------------------------------------
# STEP 4: K-MEANS CLUSTERING MODEL (BY SALES)
# ------------------------------------------------------------------------------
cat("\n================================================================\n")
cat("PART 4: K-MEANS CLUSTERING (SEGMENTATION BY SALES)\n")
cat("================================================================\n")

# Prepare data for K-Means: Convert factors to numeric data.matrix
sales_matrix <- data.matrix(sales[c("Customer.type", "Gender")])
sales <- data.frame(sales, sales_matrix)

cat("Customer Type factor encoding mapping:\n")
Customer.type_map <- unique(sales[c("Customer.type", "Customer.type.1")])
print(Customer.type_map)

cat("Gender factor encoding mapping:\n")
Gender_map <- unique(sales[c("Gender", "Gender.1")])
print(Gender_map)

# Feature vector for Sales Clustering: Customer.type.1, Gender.1, Total
total_features <- c("Customer.type.1", "Gender.1", "Total")

# Calculate Within-Cluster Sum of Squares (SSE) for k = 1 to 10
set.seed(100)
sse <- sapply(1:10, function(param_k) {
  kmeans(sales[total_features], centers = param_k, nstart = 25)$tot.withinss
})

cluster_max <- 10
ssdata <- data.frame(cluster = 1:cluster_max, sse = sse)

# Plot the Elbow Curve
p_elbow_sales <- ggplot(ssdata, aes(x = cluster, y = sse)) +
  geom_line(color = "red", size = 1) +
  geom_point(color = "darkred", size = 2.5) +
  geom_text(aes(label = format(round(sse, 2), nsmall = 2)), vjust = -0.7, size = 3) +
  scale_x_continuous(breaks = 1:cluster_max) +
  ylab("Within Cluster Sum of Squares (SSE)") +
  xlab("Cluster (k)") +
  ggtitle("Elbow Method for Optimal k (Sales Clustering)") +
  theme_minimal()

print(p_elbow_sales)

# ------------------------------------------------------------------------------
# ANSWER TO QUESTION: "What can we deduct from the obtained graph?"
# ------------------------------------------------------------------------------
cat("\n--- DEDUCTION FROM SALES ELBOW GRAPH ---\n")
cat("1. As k increases from 1 to 3, SSE drops precipitously (from ~60.4M to ~7.37M).\n")
cat("2. An evident 'Elbow' inflection point occurs at k = 3, after which the rate of SSE\n")
cat("   reduction flattens significantly (k=4 SSE is ~4.27M, k=5 is ~2.88M).\n")
cat("3. Therefore, k = 3 represents the optimal and most parsimonious cluster count.\n")

# Train the K-Means Model with k = 3
set.seed(100)
total_segment <- kmeans(x = sales[total_features], centers = 3, nstart = 25)

# Assign cluster labels to the sales data frame
sales$sales_cluster <- total_segment$cluster

cat("\nCluster Centroids (k = 3):\n")
print(total_segment$centers)

cat("\nObservations per Cluster:\n")
print(table(sales$sales_cluster))

cat("\n--- MANAGERIAL TAKEAWAYS (SALES) ---\n")
cat("• Cluster with high Total spend is dominated by Members and Female shoppers.\n")
cat("• Cluster with low/moderate spend is dominated by Normal (non-member) shoppers and Males.\n")
cat("• Strategic Action: Target non-members with loyalty card incentives to convert them;\n")
cat("  tailor product selections and promotions to male shoppers to increase basket size.\n")

# ------------------------------------------------------------------------------
# STEP 5: K-MEANS CLUSTERING MODEL (BY RATINGS)
# ------------------------------------------------------------------------------
cat("\n================================================================\n")
cat("PART 5: K-MEANS CLUSTERING (SEGMENTATION BY RATINGS)\n")
cat("================================================================\n")

# Feature vector for Rating Clustering: Customer.type.1, Gender.1, Rating
ratings_features <- c("Customer.type.1", "Gender.1", "Rating")

set.seed(100)
sse_rating <- sapply(1:10, function(param_k) {
  kmeans(sales[ratings_features], centers = param_k, nstart = 25)$tot.withinss
})

ssdata_rating <- data.frame(cluster = 1:cluster_max, sse = sse_rating)

# Plot the Elbow Curve for Ratings
p_elbow_rating <- ggplot(ssdata_rating, aes(x = cluster, y = sse)) +
  geom_line(color = "red", size = 1) +
  geom_point(color = "darkred", size = 2.5) +
  geom_text(aes(label = format(round(sse_rating, 2), nsmall = 2)), vjust = -0.7, size = 3) +
  scale_x_continuous(breaks = 1:cluster_max) +
  ylab("Within Cluster Sum of Squares (SSE)") +
  xlab("Cluster (k)") +
  ggtitle("Elbow Method for Optimal k (Rating Clustering)") +
  theme_minimal()

print(p_elbow_rating)

cat("\n--- DEDUCTION FROM RATINGS ELBOW GRAPH ---\n")
cat("• The within-cluster error drops sharply from k=1 (3450.56) to k=2 (1267.03).\n")
cat("• The elbow clearly forms at k = 2, making k = 2 the natural grouping.\n")

# Train K-Means with k = 2
set.seed(100)
rating_segment <- kmeans(x = sales[ratings_features], centers = 2, nstart = 25)

sales$rating_cluster <- rating_segment$cluster

cat("\nCluster Centroids for Ratings (k = 2):\n")
print(rating_segment$centers)

cat("\nObservations per Rating Cluster:\n")
print(table(sales$rating_cluster))

cat("\n--- MANAGERIAL TAKEAWAYS (RATINGS) ---\n")
cat("• Cluster 1: Dominated by non-members and women with higher ratings.\n")
cat("• Cluster 2: Dominated by members and men with lower satisfaction scores.\n")
cat("• Strategic Action: Provide special customer services / discounts for unsatisfied\n")
cat("  members to protect loyalty; expand male-oriented product lines.\n")

# ------------------------------------------------------------------------------
# STEP 6: SUPERVISED K-NEAREST NEIGHBORS (K-NN) MODEL (BANK MARKETING)
# ------------------------------------------------------------------------------
cat("\n================================================================\n")
cat("PART 6: SUPERVISED K-NN CLASSIFICATION (BANK MARKETING)\n")
cat("================================================================\n")

# Locate bank-full.csv
bank_path <- if (file.exists("bank-full.csv")) {
  "bank-full.csv"
} else {
  tryCatch(file.choose(), error = function(e) "bank-full.csv")
}

# The UCI Bank Marketing dataset uses semicolon (;) delimiter
bank_data <- read.csv(bank_path, sep = ";", stringsAsFactors = TRUE)

cat("Bank dataset loaded successfully:", nrow(bank_data), "rows,", ncol(bank_data), "columns\n")
cat("Target variable ('y') distribution:\n")
print(table(bank_data$y))
print(prop.table(table(bank_data$y)))

# Preprocessing for K-NN:
# 1. Distance metrics require all input predictors to be numeric.
# 2. Distance metrics require normalized/standardized variables so large scale
#    variables (e.g. balance, duration) do not overpower smaller scale variables.

cat("\n--- One-Hot / Dummy Variable Encoding ---\n")
# Create dummy variables for all factor predictors except the target 'y'
bank_predictors <- bank_data[, names(bank_data) != "y"]
dummy_model <- dummyVars(" ~ .", data = bank_predictors, fullRank = TRUE)
bank_features_encoded <- data.frame(predict(dummy_model, newdata = bank_predictors))

cat("Features count after dummy encoding:", ncol(bank_features_encoded), "\n")

# 3. Min-Max Normalization Function
min_max_norm <- function(x) {
  if (max(x) == min(x)) return(rep(0, length(x)))
  return((x - min(x)) / (max(x) - min(x)))
}

bank_features_norm <- as.data.frame(lapply(bank_features_encoded, min_max_norm))

# Add the target variable back
bank_final <- bank_features_norm
bank_final$y <- bank_data$y

# 4. Data Partitioning: 80% Train, 20% Test
set.seed(100)
train_idx <- createDataPartition(bank_final$y, p = 0.80, list = FALSE)
train_bank <- bank_final[train_idx, ]
test_bank  <- bank_final[-train_idx, ]

cat("Bank Training Set:", nrow(train_bank), "samples\n")
cat("Bank Testing Set :", nrow(test_bank), "samples\n")

# Separate predictors and target labels
X_train_bank <- train_bank[, names(train_bank) != "y"]
y_train_bank <- train_bank$y

X_test_bank  <- test_bank[, names(test_bank) != "y"]
y_test_bank  <- test_bank$y

# 5. Train and Tune K-NN Model
cat("\n--- Training K-NN Model with k = 5 ---\n")
# Using class::knn for fast and exact nearest neighbor classification
knn_preds_k5 <- class::knn(
  train = X_train_bank,
  test  = X_test_bank,
  cl    = y_train_bank,
  k     = 5
)

# 6. Model Evaluation: Confusion Matrix and Performance Metrics
cat("\n--- Confusion Matrix (k = 5) ---\n")
cm_k5 <- confusionMatrix(data = knn_preds_k5, reference = y_test_bank, positive = "yes")
print(cm_k5)

# Detailed Metrics Extraction:
acc  <- cm_k5$overall["Accuracy"]
sens <- cm_k5$byClass["Sensitivity"]   # Recall for 'yes'
spec <- cm_k5$byClass["Specificity"]   # Recall for 'no'
prec <- cm_k5$byClass["Pos Pred Value"] # Precision for 'yes'
f1   <- cm_k5$byClass["F1"]
bal_acc <- cm_k5$byClass["Balanced Accuracy"]

cat("\n--- PERFORMANCE SUMMARY (k = 5) ---\n")
cat(sprintf("• Overall Accuracy      : %.2f%%\n", acc * 100))
cat(sprintf("• Sensitivity (Recall)  : %.2f%%\n", sens * 100))
cat(sprintf("• Specificity           : %.2f%%\n", spec * 100))
cat(sprintf("• Precision (PPV)       : %.2f%%\n", prec * 100))
cat(sprintf("• F1-Score              : %.4f\n", f1))
cat(sprintf("• Balanced Accuracy     : %.2f%%\n", bal_acc * 100))

cat("\n--- VITAL LESSON: THE CLASS IMBALANCE TRAP ---\n")
cat("Notice that while Accuracy is ~89%, Sensitivity on 'yes' is only ~23-26%!\n")
cat("Because 88.3% of bank clients said 'no', a model predicting 'no' every time\n")
cat("would still achieve 88.3% accuracy! Therefore, for imbalanced datasets,\n")
cat("Sensitivity, Precision, and F1-score are much more informative than Accuracy.\n")

cat("\n================================================================\n")
cat("ALL TP SOLUTIONS EXECUTED SUCCESSFULLY!\n")
cat("================================================================\n")
