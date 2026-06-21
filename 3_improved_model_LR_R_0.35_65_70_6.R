# ============================================================
# IMPROVED MODEL 3
# 70/30 Sampling + 6 Variables + Threshold 0.35
# ============================================================

rm(list = ls())

# ============================================================
# 1. Load Packages
# ============================================================

packages <- c("caret", "pROC", "dplyr")

for (p in packages) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p)
    library(p, character.only = TRUE)
  }
}

# ============================================================
# 2. Import Data
# ============================================================

train_df <- read.csv("Table_training.csv")
test_df  <- read.csv("Test_target.csv")

# ============================================================
# 3. Convert Target Variable to Factor
# ============================================================

train_df$Caravan_Insurance <- as.factor(
  train_df$Caravan_Insurance
)

test_df$Caravan_Insurance <- as.factor(
  test_df$Caravan_Insurance
)

# ============================================================
# 4. Selected 6 Variables
# ============================================================

vars_6 <- c(
  "Num_Car_Policies",
  "Num_Boat_Policies",
  "Num_Fire_Policies",
  "Car_Insurance_Contribution",
  "Fire_Insurance",
  "Married"
)

# ============================================================
# 5. Create Reduced Dataset
# ============================================================

train_small <- train_df[
  , c(vars_6, "Caravan_Insurance")
]

# ============================================================
# 6. Create 70/30 Balanced Dataset
# ============================================================

set.seed(123)

# Separate classes
majority_class <- train_small[
  train_small$Caravan_Insurance == 0,
]

minority_class <- train_small[
  train_small$Caravan_Insurance == 1,
]

# Target minority size
target_minority_size <- round(
  nrow(majority_class) * (30 / 70)
)

# Upsample minority class
minority_upsampled <- minority_class[
  sample(
    1:nrow(minority_class),
    size = target_minority_size,
    replace = TRUE
  ),
]

# Combine datasets
balanced_train <- rbind(
  majority_class,
  minority_upsampled
)

# Shuffle rows
balanced_train <- balanced_train[
  sample(nrow(balanced_train)),
]

# Convert target to factor
balanced_train$Caravan_Insurance <- as.factor(
  balanced_train$Caravan_Insurance
)

# ============================================================
# 7. Check Ratio
# ============================================================

table(balanced_train$Caravan_Insurance)

prop.table(
  table(balanced_train$Caravan_Insurance)
)

# ============================================================
# 8. Logistic Regression Model
# ============================================================

formula_6 <- as.formula(
  paste(
    "Caravan_Insurance ~",
    paste(vars_6, collapse = " + ")
  )
)

model_70_30_035 <- glm(
  formula_6,
  data = balanced_train,
  family = binomial
)

summary(model_70_30_035)

# ============================================================
# 9. Predict Probabilities
# ============================================================

test_df$prob_70_30_035 <- predict(
  model_70_30_035,
  newdata = test_df,
  type = "response"
)

# ============================================================
# 10. Apply Threshold = 0.35
# ============================================================

test_df$pred_70_30_035 <- ifelse(
  test_df$prob_70_30_035 >= 0.35,
  1,
  0
)

test_df$pred_70_30_035 <- as.factor(
  test_df$pred_70_30_035
)

# ============================================================
# 11. Confusion Matrix
# ============================================================

confusionMatrix(
  test_df$pred_70_30_035,
  test_df$Caravan_Insurance,
  positive = "1"
)

# ============================================================
# 12. ROC and AUC
# ============================================================

roc_70_30_035 <- roc(
  response = test_df$Caravan_Insurance,
  predictor = test_df$prob_70_30_035
)

auc(roc_70_30_035)

plot(
  roc_70_30_035,
  main = "ROC Curve - 70/30 LR Model (Threshold 0.35)"
)

