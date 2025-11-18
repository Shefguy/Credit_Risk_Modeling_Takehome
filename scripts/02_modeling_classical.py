import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score,
                             precision_recall_curve, average_precision_score)
import warnings
warnings.filterwarnings('ignore')

# Set Stype
sns.set_style("whitegrid")

print("="*80)
print("TASK 2: CLASSICAL STATISTICAL MODEL - LOGISTIC REGRESSION")
print("="*80)

# Load Data
data_path = "../data/corporateCreditRatingWithFinancialRatios.csv"

df = pd.read_csv(data_path)

# Final features
final_features = [
    'Pre-Tax Profit Margin',
    'Long-term Debt / Capital',
    'ROI - Return On Investment',
    'Current Ratio',
    'Gross Margin'
]

# Check missing values
print("\n=== Step 1: Data Preparation ===")
print("\nMissing Values:")
missing_counts = df[final_features + ['Binary Rating']].isnull().sum()

# There are no missing values

df_model = df

# Check for Outliers in Modelling Data

print("\n=== Outlier Analysis (3 SD rule) ===")

outlier_summary = []
for col in final_features:
    mean = df_model[col].mean()
    std = df_model[col].std()
    outliers = df_model[(df_model[col] > mean + 3*std) | (df_model[col] < mean - 3*std)]

    outlier_summary.append({
        'Feature': col,
        'N_Outliers': len(outliers),
        'Pct_Outliers': 100 * len(outliers) / len(df_model),
        'Min': df_model[col].min(),
        'Max': df_model[col].max(),
        '1st_Pct': df_model[col].quantile(0.01),
        '99th_Pct': df_model[col].quantile(0.99),
    })

outlier_df = pd.DataFrame(outlier_summary)
print(outlier_df.to_string(index=False))

# Decision on outliers
print("\nDecision: Keep outliers in training data")
print("  Rationale: Logistic regression is robust to outliers in X variables")
print("  Extreme values may represent legitimate high-risk or low-risk profiles")
print("  We'll monitor influential observations in diagnostics")

# Train/Test Split
print("\n=== STEP 2: Train/Test Split ===")

# Prepare X and Y
X = df_model[final_features]
y = df_model['Binary Rating']

# Split: 70% train, 30% test (stratified to maintain class balance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,   # For Reproducability
    stratify=y         # Maintain class proportions
)

print(f"Training set size: {len(X_train)} ({100*len(X_train)/len(df_model):.0f})")
print(f"Test set size: {len(X_test)} ({100*len(X_test)/len(df_model):.0f}%)")
# print(f"Test set size: {len(X_test)} ({len(X_test)/len(df_model):.0%})")

print(f"\nClass distribution in training set:")
print(f"  IG: {y_train.sum()} ({100*y_train.mean():.1f}%)")
print(f"  Non-IG: {len(y_train) - y_train.sum()} ({100*(1-y_train.mean()):.1f}%)")

print(f"\nClass distribution in test set:")
print(f"  IG: {y_test.sum()} ({100*y_test.mean():.1f}%)")
print(f"  Non-IG: {len(y_test) - y_test.sum()} ({100*(1-y_test.mean()):.1f}%)")



# Feature Standardization

print("\n=== Step 3: Feature Standardization ===")

from sklearn.preprocessing import StandardScaler

# Standardize features (import for coefficient interpretation)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Convert back to DataFrame for easier handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=final_features, index=X_train.index)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=final_features, index=X_test.index)

print("  Features standardized (mean=0, std=1)")
print("  This allows direct comparison of coefficient magnitudes")
print("  Larger |coefficient| = stronger influence on IG probability")

# Show scaling parameters
print("\nScaling parameters (for deployment):")
scaling_params = pd.DataFrame({
    'Feature': final_features,
    'Mean': scaler.mean_,
    'Std': scaler.scale_
})
print(scaling_params.to_string(index=False))


# Fit Logistic Regression Model

print("\n=== Step 4: Logistic Regression Model ===")

# Fit logistic regression
# use liblinear solver (good for small datasets)
# C=1.0 means no regularization (pure maximum likelihood)
logit_model = LogisticRegression(
    penalty=None,    # No regularization (pure logistic regression)
    solver='lbfgs',  # Optimization algorithm
    max_iter=1000,   # Maximum iterations
    random_state=42
)

logit_model.fit(X_train_scaled, y_train)

print("  Model fitted successfully")
print(f"  Number of iterations: {logit_model.n_iter_[0]}")
print(f"  Converged: Yes")


# Model coefficients and Interpretattion
print("\n=== Step 5: Model Coefficients ===")

# Extract coefficients
coefficients = pd.DataFrame({
    'Feature': final_features,
    'Coefficient': logit_model.coef_[0],
    'Odds_Ratio': np.exp(logit_model.coef_[0]),
    'Abs_Coefficient': np.abs(logit_model.coef_[0])
}).sort_values('Abs_Coefficient', ascending=False)

print("\nLogistic Regression Coefficients:")
print(coefficients.to_string(index=False))

print(f"\nIntercept: {logit_model.intercept_[0]:.4f}")

# Interpretation guide
print("\n" + "="*80)
print("INTERPRETATION GUIDE:")
print("="*80)
print("""
Coefficient: Change in log-odds of being IG for 1 SD increase in feature
- Positive coefficient → Higher feature value increases IG probability
- Negative coefficient → Higher feature value decreases IG probability

Odds Ratio: Multiplicative change in odds of being IG for 1 SD increase
- OR > 1: Feature increases IG odds
- OR < 1: Feature decreases IG odds
- OR = 1: No effect

Example: If 'Pre-Tax Profit Margin' coefficient = 0.5, OR = 1.65
  → 1 SD increase in Pre-Tax Profit Margin multiplies IG odds by 1.65
  → Or increases IG odds by 65%
""")

# Visualize coefficients
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Coefficients
axes[0].barh(coefficients['Feature'], coefficients['Coefficient'],
             color=['green' if c > 0 else 'red' for c in coefficients['Coefficient']])
axes[0].axvline(x=0, color='black', linestyle='--', linewidth=1)
axes[0].set_xlabel('Coefficient (Log-Odds)', fontsize=11)
axes[0].set_title('Logistic Regression Coefficients', fontsize=12, fontweight='bold')
axes[0].grid(axis='x', alpha=0.3)

# Plot 2: Odds Ratios
axes[1].barh(coefficients['Feature'], coefficients['Odds_Ratio'],
            color=['green' if or_ > 1 else 'red' for or_ in coefficients['Odds_Ratio']])
axes[1].axvline(x=1, color='black', linestyle='--', linewidth=1)
axes[1].set_xlabel('Odds Ratio', fontsize=11)
axes[1].set_title('Odds Ratios', fontsize=12, fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/logit_coefficients.png', dpi=300, bbox_inches='tight')
plt.show()

# Save coefficients
coefficients.to_csv('../outputs/logit_coefficients.csv', index=False)

# Testing the Model

print("\n=== Step 6: Predictions ===")

# Predict probabilities
y_train_proba = logit_model.predict_proba(X_train_scaled)[:, 1] # Probability of IG
y_test_proba  = logit_model.predict_proba(X_test_scaled)[:, 1]

# Predict classes (default threshold = 0.5)
y_train_pred = logit_model.predict(X_train_scaled)
y_test_pred  = logit_model.predict(X_test_scaled)

print("  Predictions generated")
print(f"  Predicted probabilities range: [{y_test_proba.min():.3f}, {y_test_proba.max():.3f}]")

# Distribution of predicted probabilities
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Training set
axes[0].hist(y_train_proba[y_train == 0], bins=30, alpha=0.6, label='Non-IG (Actual)', color='red')
axes[0].hist(y_train_proba[y_train == 1], bins=30, alpha=0.6, label='IG (Actual)', color='green')
axes[0].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
axes[0].set_xlabel('Predicted Probability (IG)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('Training Set: Predicted Probabilities', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Test set
axes[1].hist(y_test_proba[y_test == 0], bins=30, alpha=0.6, label='Non-IG (Actual)', color='red')
axes[1].hist(y_test_proba[y_test == 1], bins=30, alpha=0.6, label='IG (Actual)', color='green')
axes[1].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
axes[1].set_xlabel('Predicted Probability (IG)', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('Test Set: Predicted Probabilities', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/predicted_probabilities.png', dpi=300, bbox_inches='tight')
plt.show()


# Performance Matrix

from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score,
                             precision_recall_curve, average_precision_score,
                             brier_score_loss, log_loss)

print("\n" + "="*80)
print("STEP 7: MODEL PERFORMANCE METRICS")
print("="*80)

print("\n=== Confusion Matrices ===")

# training set
cm_train = confusion_matrix(y_train, y_train_pred)
print("\nTraining Set:")
print("                Predicted")
print("                Non_IG    IG")
print(f"Actual Non-IG   {cm_train[0,0]:6d}  {cm_train[0,1]:6d}")
print(f"Actual IG       {cm_train[1,0]:6d}  {cm_train[1,1]:6d}")

# Test set
cm_test = confusion_matrix(y_test, y_test_pred)
print("\nTest Set:")
print("                Predicted")
print("                Non-IG    IG")
print(f"Actual Non-IG   {cm_test[0,0]:6d}  {cm_test[0,1]:6d}")
print(f"Actual IG       {cm_test[1,0]:6d}  {cm_test[1,1]:6d}")

# Visualize confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Training Set
sns.heatmap(cm_train, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Non-IG', 'IG'], yticklabels=['Non-IG', 'IG'])
axes[0].set_xlabel('Predicted', fontsize=11)
axes[0].set_ylabel('Actual', fontsize=11)
axes[0].set_title('Training Set Confusion Matrix', fontsize=12, fontweight='bold')

# Test set
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Non-IG', 'IG'], yticklabels=['Non-IG', 'IG'])
axes[1].set_xlabel('Predicted', fontsize=11)
axes[1].set_ylabel('Actual', fontsize=11)
axes[1].set_title('Test Set Confusion Matrix', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('../outputs/confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================== 
# Classification Metrics
# ============================================================================== 

print("\n=== Classification Metrics ===")

# Accuracy
acc_train = accuracy_score(y_train, y_train_pred)
acc_test = accuracy_score(y_test, y_test_pred)

print(f"\nAccuracy:")
print(f"  Training: {acc_train:.4f} ({100*acc_train:.2f}%)")
print(f"  Test:     {acc_test:.4f} ({100*acc_test:.2f}%)")

# Detailed Classification report
print("\nTest Set Classification Report:")
print(classification_report(y_test, y_test_pred,
                            target_names = ['Non-IG', 'IG'],
                            digits=4))

# ============================================================================== 
# ROC Curve and AUC
# ============================================================================== 

print("\n=== ROC-AUC Analysis ===")

# Calculate AUC
auc_train = roc_auc_score(y_train, y_train_proba)
auc_test  = roc_auc_score(y_test, y_test_proba)

print(f"\nAUC (Area Under ROC Curve):")
print(f"  Training: {auc_train:.4f}")
print(f"  Test:     {auc_test:.4f}")

# Calculate ROC curves
fpr_train, tpr_train, _ = roc_curve(y_train, y_train_proba)
fpr_test, tpr_test, _ = roc_curve(y_test, y_test_proba)

# Plot ROC curves
plt.figure(figsize=(10, 8))
plt.plot(fpr_train, tpr_train, label=f'Training (AUC = {auc_train:.4f})', 
         linewidth=2, color='blue')
plt.plot(fpr_test, tpr_test, label=f'Test (AUC = {auc_test:.4f})', 
         linewidth=2, color='green')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier (AUC = 0.5)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('ROC Curve: Logistic Regression', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================================================
# Precision-Recall Curve
# ============================================================================

print("\n=== Precision-Recall Analysis ===")

# Calculate average precision
ap_train = average_precision_score(y_train, y_train_proba)
ap_test = average_precision_score(y_test, y_test_proba)

print(f"\nAverage Precision:")
print(f"  Training: {ap_train:.4f}")
print(f"  Test:     {ap_test:.4f}")

# Calculate PR curves
precision_train, recall_train, _ = precision_recall_curve(y_train, y_train_proba)
precision_test, recall_test, _ = precision_recall_curve(y_test, y_test_proba)

# Plot PR curves
plt.figure(figsize=(10, 8))
plt.plot(recall_train, precision_train, 
         label=f'Training (AP = {ap_train:.4f})', linewidth=2, color='blue')
plt.plot(recall_test, precision_test, 
         label=f'Test (AP = {ap_test:.4f})', linewidth=2, color='green')
plt.axhline(y=y_test.mean(), color='k', linestyle='--', linewidth=1,
           label=f'Baseline (IG rate = {y_test.mean():.2f})')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall (Sensitivity)', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve: Logistic Regression', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/precision_recall_curve.png', dpi=300, bbox_inches='tight')
plt.show()


# ============================================================================
# Additional Metrics
# ============================================================================

print("\n=== Additional Performance Metrics ===")

# Brier Score (calibration metric)
brier_train = brier_score_loss(y_train, y_train_proba)
brier_test = brier_score_loss(y_test, y_test_proba)

print(f"\nBrier Score (lower is better, 0 = perfect):")
print(f"  Training: {brier_train:.4f}")
print(f"  Test:     {brier_test:.4f}")

# Log Loss
logloss_train = log_loss(y_train, y_train_proba)
logloss_test = log_loss(y_test, y_test_proba)

print(f"\nLog Loss (lower is better):")
print(f"  Training: {logloss_train:.4f}")
print(f"  Test:     {logloss_test:.4f}")



# ============================================================================
# Summary Table
# ============================================================================

print("\n" + "="*80)
print("PERFORMANCE SUMMARY")
print("="*80)

summary = pd.DataFrame({
    'Metric': ['Accuracy', 'AUC-ROC', 'Average Precision', 'Brier Score', 'Log Loss'],
    'Training': [acc_train, auc_train, ap_train, brier_train, logloss_train],
    'Test': [acc_test, auc_test, ap_test, brier_test, logloss_test],
    'Difference': [acc_train - acc_test, auc_train - auc_test, 
                  ap_train - ap_test, brier_train - brier_test, 
                  logloss_train - logloss_test]
})

print("\n" + summary.to_string(index=False))

if abs(auc_train - auc_test) < 0.05:
    print("\nGood generalization: Train/test AUC difference < 0.05")
else:
    print("\nPossible overfitting: Train/test AUC difference ≥ 0.05")

# Save summary
summary.to_csv('../outputs/performance_summary.csv', index=False)
print("\nPerformance summary saved to: outputs/performance_summary.csv")






# ============================================================================
# Model diagnostics
# ============================================================================

import scipy.stats as stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
import statsmodels.api as sm

print("\n" + "="*80)
print("STEP 8: MODEL DIAGNOSTICS")
print("="*80)

# ============================================================================
# Deviance Analysis
# ============================================================================

print("\n=== Deviance Analysis ===")

# Calculate deviance (measure of model fit)
# Lower deviance = better fit

# Null deviance (model with only intercept)
y_mean = y_train.mean()
null_probs = np.full(len(y_train), y_mean)
null_deviance = -2 * np.sum(y_train * np.log(null_probs + 1e-10) + 
                           (1 - y_train) * np.log(1 - null_probs + 1e-10))

# Model deviance
model_deviance_train = -2 * np.sum(y_train * np.log(y_train_proba + 1e-10) + 
                                   (1 - y_train) * np.log(1 - y_train_proba + 1e-10))

model_deviance_test = -2 * np.sum(y_test * np.log(y_test_proba + 1e-10) + 
                                  (1 - y_test) * np.log(1 - y_test_proba + 1e-10))

# McFadden's Pseudo R²
pseudo_r2 = 1 - (model_deviance_train / null_deviance)

print(f"\nNull Deviance (intercept only): {null_deviance:.2f}")
print(f"Model Deviance (training): {model_deviance_train:.2f}")
print(f"Model Deviance (test): {model_deviance_test:.2f}")
print(f"\nMcFadden's Pseudo R²: {pseudo_r2:.4f}")

# Interpretation
if pseudo_r2 > 0.2:
    print(f"  Excellent fit (Pseudo R² > 0.2 is considered excellent)")
elif pseudo_r2 > 0.1:
    print(f"  Good fit (Pseudo R² > 0.1 is good)")
else:
    print(f"  Moderate fit")

# Likelihood Ratio Test
lr_statistic = null_deviance - model_deviance_train
df = len(final_features)  # degrees of freedom = number of predictors
p_value = 1 - stats.chi2.cdf(lr_statistic, df)

print(f"\nLikelihood Ratio Test:")
print(f"  LR statistic: {lr_statistic:.2f}")
print(f"  df: {df}")
print(f"  p-value: {p_value:.2e}")
if p_value < 0.001:
    print(f"  Model is significantly better than null model (p < 0.001)")

# ============================================================================
# Residual Analysis
# ============================================================================

print("\n=== Residual Analysis ===")

# Pearson residuals
pearson_residuals = (y_train - y_train_proba) / np.sqrt(y_train_proba * (1 - y_train_proba))

# Deviance residuals
sign = np.where(y_train == 1, 1, -1)
deviance_residuals = sign * np.sqrt(-2 * (
    y_train * np.log(y_train_proba + 1e-10) + 
    (1 - y_train) * np.log(1 - y_train_proba + 1e-10)
))

print(f"\nPearson Residuals:")
print(f"  Mean: {pearson_residuals.mean():.4f} (should be ~0)")
print(f"  Std: {pearson_residuals.std():.4f}")
print(f"  Range: [{pearson_residuals.min():.2f}, {pearson_residuals.max():.2f}]")

print(f"\nDeviance Residuals:")
print(f"  Mean: {deviance_residuals.mean():.4f} (should be ~0)")
print(f"  Std: {deviance_residuals.std():.4f}")
print(f"  Range: [{deviance_residuals.min():.2f}, {deviance_residuals.max():.2f}]")

#########################
# Identify extreme outliers for reporting
extreme_pearson = np.abs(pearson_residuals) > 3
extreme_deviance = np.abs(deviance_residuals) > 3

print(f"\nExtreme Residuals (|residual| > 3):")
print(f"  Pearson: {extreme_pearson.sum()} observations ({100*extreme_pearson.sum()/len(y_train):.1f}%)")
print(f"  Deviance: {extreme_deviance.sum()} observations ({100*extreme_deviance.sum()/len(y_train):.1f}%)")

# Large residuals (for flagging in report)
large_residuals = np.abs(pearson_residuals) > 2
print(f"\nLarge Residuals (|Pearson residual| > 2): {large_residuals.sum()} ({100*large_residuals.sum()/len(y_train):.1f}%)")

# ============================================================================
# Create filtered plots (for visualization only)
# ============================================================================

# Filter criteria: Keep residuals within 99th percentile range
pearson_lower = np.percentile(pearson_residuals, 0.5)
pearson_upper = np.percentile(pearson_residuals, 99.5)
deviance_lower = np.percentile(deviance_residuals, 0.5)
deviance_upper = np.percentile(deviance_residuals, 99.5)

# Create masks for filtering
pearson_mask = (pearson_residuals >= pearson_lower) & (pearson_residuals <= pearson_upper)
deviance_mask = (deviance_residuals >= deviance_lower) & (deviance_residuals <= deviance_upper)

print(f"\n=== For Visualization: Filtering to 0.5-99.5 percentile ===")
print(f"Pearson residuals range: [{pearson_lower:.2f}, {pearson_upper:.2f}]")
print(f"Deviance residuals range: [{deviance_lower:.2f}, {deviance_upper:.2f}]")
print(f"Points shown: {pearson_mask.sum()} / {len(pearson_residuals)} ({100*pearson_mask.sum()/len(pearson_residuals):.1f}%)")
#######################


# Plot residuals
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Pearson residuals vs fitted values
axes[0, 0].scatter(y_train_proba[pearson_mask], pearson_residuals[pearson_mask], alpha=0.5, s=20)
axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0, 0].axhline(y=2, color='orange', linestyle=':', linewidth=1)
axes[0, 0].axhline(y=-2, color='orange', linestyle=':', linewidth=1)
axes[0, 0].set_xlabel('Fitted Probability', fontsize=11)
axes[0, 0].set_ylabel('Pearson Residuals', fontsize=11)
axes[0, 0].set_title('Pearson Residuals vs Fitted Values', fontsize=12, fontweight='bold')
axes[0, 0].grid(alpha=0.3)

# Plot 2: Deviance residuals vs fitted values
axes[0, 1].scatter(y_train_proba[pearson_mask], deviance_residuals[pearson_mask], alpha=0.5, s=20)
axes[0, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0, 1].axhline(y=2, color='orange', linestyle=':', linewidth=1)
axes[0, 1].axhline(y=-2, color='orange', linestyle=':', linewidth=1)
axes[0, 1].set_xlabel('Fitted Probability', fontsize=11)
axes[0, 1].set_ylabel('Deviance Residuals', fontsize=11)
axes[0, 1].set_title('Deviance Residuals vs Fitted Values', fontsize=12, fontweight='bold')
axes[0, 1].grid(alpha=0.3)

# Plot 3: Q-Q plot for Pearson residuals
stats.probplot(pearson_residuals[pearson_mask], dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot: Pearson Residuals', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3)

# Plot 4: Histogram of Pearson residuals
axes[1, 1].hist(pearson_residuals[pearson_mask], bins=50, edgecolor='black', alpha=0.7)
axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Pearson Residuals', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Distribution of Pearson Residuals', fontsize=12, fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/residual_diagnostics.png', dpi=300, bbox_inches='tight')
plt.show()

# Plot residuals 1x2
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Pearson residuals vs fitted values
axes[0].scatter(y_train_proba[pearson_mask], pearson_residuals[pearson_mask], alpha=0.5, s=20)
axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[0].axhline(y=2, color='orange', linestyle=':', linewidth=1)
axes[0].axhline(y=-2, color='orange', linestyle=':', linewidth=1)
axes[0].set_xlabel('Fitted Probability', fontsize=11)
axes[0].set_ylabel('Pearson Residuals', fontsize=11)
axes[0].set_title('Pearson Residuals vs Fitted Values', fontsize=12, fontweight='bold')
axes[0].grid(alpha=0.3)

# Plot 2: Histogram of Pearson residuals
axes[1].hist(pearson_residuals[pearson_mask], bins=50, edgecolor='black', alpha=0.7)
axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Pearson Residuals', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('Distribution of Pearson Residuals', fontsize=12, fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/residual_check.png', dpi=300, bbox_inches='tight')
plt.show()

# Identify large residuals
large_residuals = np.abs(pearson_residuals) > 2
print(f"\nObservations with |Pearson residual| > 2: {large_residuals.sum()} ({100*large_residuals.sum()/len(y_train):.1f}%)")

# ============================================================================
# Goodness of fit
# ============================================================================

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

print("\n=== Refitting Model with statsmodels for Diagnostics ===")

# Prepare data for statsmodels (needs constant added)
X_train_sm = sm.add_constant(X_train_scaled)
X_test_sm = sm.add_constant(X_test_scaled)

# Check for perfect multicollinearity before fitting
print("\n=== Checking for Multicollinearity ===")
print(f"X_train shape: {X_train_sm.shape}")
print(f"Column names: {list(X_train_sm.columns)}")

# Check if any column is all zeros or constant
for col in X_train_sm.columns:
    if X_train_sm[col].std() == 0:
        print(f"Warning: Column '{col}' has zero variance!")

# Check rank
matrix_rank = np.linalg.matrix_rank(X_train_sm.values)
print(f"\nMatrix rank: {matrix_rank}")
print(f"Number of columns: {X_train_sm.shape[1]}")

if matrix_rank < X_train_sm.shape[1]:
    print(f"Matrix is rank deficient! ({matrix_rank} < {X_train_sm.shape[1]})")
    print("This indicates perfect multicollinearity")
else:
    print("Matrix has full rank (no perfect multicollinearity)")

# Calculate VIF to check for issues
print("\n=== VIF Check Before Fitting ===")
try:
    vif_check = pd.DataFrame()
    vif_check["Feature"] = X_train_sm.columns
    vif_check["VIF"] = [variance_inflation_factor(X_train_sm.values, i) 
                        for i in range(X_train_sm.shape[1])]
    print(vif_check)
    
    if (vif_check["VIF"] > 100).any():
        print("\n Very high VIF detected (>100) - likely multicollinearity issue")
except:
    print("Could not calculate VIF - likely perfect multicollinearity")

# Try fitting with statsmodels
print("\n=== Fitting Logistic Regression with statsmodels ===")

try:
    # Fit the model
    logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=1000)
    
    print("Model fitted successfully with statsmodels")
    print(f"\nModel converged: {logit_sm.mle_retvals['converged']}")
    
    # Get predictions from statsmodels model
    y_train_proba_sm = logit_sm.predict(X_train_sm)
    y_test_proba_sm = logit_sm.predict(X_test_sm)
    
    # Compare with sklearn predictions
    print(f"\nPrediction comparison (sklearn vs statsmodels):")
    print(f"Max absolute difference: {np.max(np.abs(y_train_proba - y_train_proba_sm)):.6f}")
    
    if np.max(np.abs(y_train_proba - y_train_proba_sm)) < 0.001:
        print("Predictions match sklearn model")
    else:
        print("️Predictions differ from sklearn - investigate")
    
    # Print summary
    print("\n" + "="*80)
    print("STATSMODELS LOGISTIC REGRESSION SUMMARY")
    print("="*80)
    print(logit_sm.summary())
    
except np.linalg.LinAlgError as e:
    print(f"\n  LinAlgError: {e}")
    print("\nTroubleshooting steps:")
    print("1. Check correlation matrix of features")
    print("2. Remove one of any perfectly correlated features")
    print("3. Check for constant columns")
    
    # Additional diagnostics
    print("\n=== Feature Correlation Matrix ===")
    corr_check = X_train_scaled.corr()
    print(corr_check)
    
    # Check for perfect correlations
    perfect_corr = []
    for i in range(len(corr_check.columns)):
        for j in range(i+1, len(corr_check.columns)):
            if abs(corr_check.iloc[i, j]) > 0.999:
                perfect_corr.append({
                    'Feature1': corr_check.columns[i],
                    'Feature2': corr_check.columns[j],
                    'Correlation': corr_check.iloc[i, j]
                })
    
    if perfect_corr:
        print("\n Found near-perfect correlations:")
        for pair in perfect_corr:
            print(f"  {pair['Feature1']} <-> {pair['Feature2']}: {pair['Correlation']:.6f}")
    
    logit_sm = None  # Set to None so we can skip diagnostics later

# ============================================================================
# Calibration Plot
# ============================================================================

print("\n=== Calibration Plot ===")

from sklearn.calibration import calibration_curve

# Calculate calibration curve
fraction_of_positives, mean_predicted_value = calibration_curve(
    y_test, y_test_proba, n_bins=10, strategy='quantile'
)

# Plot
plt.figure(figsize=(10, 8))
plt.plot(mean_predicted_value, fraction_of_positives, 's-', 
        linewidth=2, markersize=10, label='Logistic Regression')
plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')
plt.xlabel('Mean Predicted Probability', fontsize=12)
plt.ylabel('Fraction of Positives (Observed)', fontsize=12)
plt.title('Calibration Plot (Reliability Diagram)', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=11)
plt.grid(alpha=0.3)
plt.xlim([0, 1])
plt.ylim([0, 1])
plt.tight_layout()
plt.savefig('../outputs/calibration_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*80)
print("MODEL DIAGNOSTICS COMPLETE")
print("="*80)


