# ============================================================
# ROBUST C5.0 MODEL 2
# 70/30 Sampling + 6 Variables + Threshold 0.40
# Whole Test Data
# ============================================================

rm(list = ls())

packages <- c("caret", "pROC", "dplyr", "C50")

for (p in packages) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p)
    library(p, character.only = TRUE)
  }
}

# 1. Load data
train_df <- read.csv("Table_training.csv")
test_df  <- read.csv("Test_target.csv")

# 2. Convert target
train_df$Caravan_Insurance <- factor(train_df$Caravan_Insurance, levels = c(0, 1))
test_df$Caravan_Insurance  <- factor(test_df$Caravan_Insurance, levels = c(0, 1))

# 3. Selected 6 variables
vars_6 <- c(
  "Num_Car_Policies",
  "Num_Boat_Policies",
  "Num_Fire_Policies",
  "Car_Insurance_Contribution",
  "Fire_Insurance",
  "Married"
)

# 4. Check variables exist
missing_train <- setdiff(vars_6, names(train_df))
missing_test  <- setdiff(vars_6, names(test_df))

if (length(missing_train) > 0) {
  stop(paste("Missing in training data:", paste(missing_train, collapse = ", ")))
}

if (length(missing_test) > 0) {
  stop(paste("Missing in test data:", paste(missing_test, collapse = ", ")))
}

# 5. Prepare data
train_small <- train_df[, c(vars_6, "Caravan_Insurance")]
test_small  <- test_df[, c(vars_6, "Caravan_Insurance")]

train_small <- na.omit(train_small)
test_small  <- na.omit(test_small)

# 6. Create 70/30 balanced training data
set.seed(123)

majority_class <- train_small[train_small$Caravan_Insurance == 0, ]
minority_class <- train_small[train_small$Caravan_Insurance == 1, ]

target_minority_size <- round(nrow(majority_class) * (30 / 70))

minority_upsampled <- minority_class[
  sample(
    1:nrow(minority_class),
    size = target_minority_size,
    replace = TRUE
  ),
]

balanced_train <- rbind(majority_class, minority_upsampled)
balanced_train <- balanced_train[sample(nrow(balanced_train)), ]

balanced_train$Caravan_Insurance <- factor(
  balanced_train$Caravan_Insurance,
  levels = c(0, 1)
)

cat("Balanced training ratio:\n")
print(table(balanced_train$Caravan_Insurance))
print(prop.table(table(balanced_train$Caravan_Insurance)))

# 7. Build C5.0 model
formula_6 <- as.formula(
  paste("Caravan_Insurance ~", paste(vars_6, collapse = " + "))
)

set.seed(123)

c50_model <- C5.0(
  formula_6,
  data = balanced_train,
  trials = 10
)

summary(c50_model)

# 8. Predict probabilities
test_prob <- predict(
  c50_model,
  newdata = test_small,
  type = "prob"
)

test_small$c50_prob <- test_prob[, "1"]

# 9. Threshold analysis function
evaluate_threshold <- function(threshold_value) {
  
  pred <- ifelse(test_small$c50_prob >= threshold_value, 1, 0)
  pred <- factor(pred, levels = c(0, 1))
  
  cm <- confusionMatrix(
    pred,
    test_small$Caravan_Insurance,
    positive = "1"
  )
  
  data.frame(
    Threshold = threshold_value,
    Accuracy = round(cm$overall["Accuracy"], 4),
    Sensitivity = round(cm$byClass["Sensitivity"], 4),
    Specificity = round(cm$byClass["Specificity"], 4),
    Precision = round(cm$byClass["Precision"], 4),
    Balanced_Accuracy = round(cm$byClass["Balanced Accuracy"], 4),
    True_Buyers = cm$table["1", "1"],
    False_Positives = cm$table["1", "0"],
    False_Negatives = cm$table["0", "1"],
    True_NonBuyers = cm$table["0", "0"]
  )
}

# 10. Threshold comparison
thresholds <- c(0.30, 0.35, 0.40, 0.45, 0.50)

threshold_results <- do.call(
  rbind,
  lapply(thresholds, evaluate_threshold)
)

cat("\nThreshold Performance Comparison:\n")
print(threshold_results)

# 11. Final threshold = 0.40
final_threshold <- 0.40

test_small$c50_pred <- ifelse(test_small$c50_prob >= final_threshold, 1, 0)

test_small$c50_pred <- factor(
  test_small$c50_pred,
  levels = c(0, 1)
)

cm_c50 <- confusionMatrix(
  test_small$c50_pred,
  test_small$Caravan_Insurance,
  positive = "1"
)

cat("\nFinal Confusion Matrix:\n")
print(cm_c50)

# 12. ROC and AUC
roc_c50 <- roc(
  response = test_small$Caravan_Insurance,
  predictor = test_small$c50_prob,
  levels = c("0", "1"),
  direction = "<"
)

auc_c50 <- auc(roc_c50)

cat("\nAUC:\n")
print(auc_c50)

plot(
  roc_c50,
  main = "ROC Curve - Robust C5.0 Model, 6 Variables"
)

# 13. 5-fold cross-validation for stability
set.seed(123)

folds <- createFolds(
  balanced_train$Caravan_Insurance,
  k = 5
)

cv_results <- data.frame()

for (i in 1:5) {
  
  train_fold <- balanced_train[-folds[[i]], ]
  valid_fold <- balanced_train[folds[[i]], ]
  
  model_fold <- C5.0(
    formula_6,
    data = train_fold,
    trials = 10
  )
  
  prob_fold <- predict(
    model_fold,
    newdata = valid_fold,
    type = "prob"
  )[, "1"]
  
  pred_fold <- ifelse(prob_fold >= final_threshold, 1, 0)
  pred_fold <- factor(pred_fold, levels = c(0, 1))
  
  cm_fold <- confusionMatrix(
    pred_fold,
    valid_fold$Caravan_Insurance,
    positive = "1"
  )
  
  roc_fold <- roc(
    response = valid_fold$Caravan_Insurance,
    predictor = prob_fold,
    levels = c("0", "1"),
    direction = "<"
  )
  
  auc_fold <- auc(roc_fold)
  
  cv_results <- rbind(
    cv_results,
    data.frame(
      Fold = i,
      AUC = round(as.numeric(auc_fold), 4),
      Accuracy = round(cm_fold$overall["Accuracy"], 4),
      Sensitivity = round(cm_fold$byClass["Sensitivity"], 4),
      Specificity = round(cm_fold$byClass["Specificity"], 4),
      Balanced_Accuracy = round(cm_fold$byClass["Balanced Accuracy"], 4)
    )
  )
}

cat("\nCross-validation results:\n")
print(cv_results)

cat("\nAverage CV AUC:", round(mean(cv_results$AUC), 4), "\n")
cat("CV AUC SD:", round(sd(cv_results$AUC), 4), "\n")

# 14. Final results table
final_results <- data.frame(
  Model = "Robust C5.0: 70/30, 6 vars",
  Variables = length(vars_6),
  Threshold = final_threshold,
  Accuracy = round(cm_c50$overall["Accuracy"], 4),
  Sensitivity = round(cm_c50$byClass["Sensitivity"], 4),
  Specificity = round(cm_c50$byClass["Specificity"], 4),
  Precision = round(cm_c50$byClass["Precision"], 4),
  Balanced_Accuracy = round(cm_c50$byClass["Balanced Accuracy"], 4),
  AUC = round(as.numeric(auc_c50), 4),
  CV_AUC_Mean = round(mean(cv_results$AUC), 4),
  CV_AUC_SD = round(sd(cv_results$AUC), 4),
  True_Buyers = cm_c50$table["1", "1"],
  False_Positives = cm_c50$table["1", "0"],
  False_Negatives = cm_c50$table["0", "1"],
  True_NonBuyers = cm_c50$table["0", "0"]
)

cat("\nFinal Results:\n")
print(final_results)

# 15. Export results
write.csv(threshold_results, "C50_6Vars_Threshold_Analysis.csv", row.names = FALSE)
write.csv(cv_results, "C50_6Vars_CrossValidation_Results.csv", row.names = FALSE)
write.csv(final_results, "C50_6Vars_Final_Results.csv", row.names = FALSE)
write.csv(test_small, "C50_6Vars_Test_Predictions.csv", row.names = FALSE)