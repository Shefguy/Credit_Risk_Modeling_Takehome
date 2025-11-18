import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score, classification_report,
                            confusion_matrix, roc_curve, precision_recall_curve,
                            average_precision_score, brier_score_loss, log_loss)
import shap

print("="*80)
print("TASK 3: MACHINE LEARNING MODEL - GRADIENT BOOSTING")
print("="*80)

# ============================================================================
# Algorithm Choice Justification
# ============================================================================

print("\n=== ALGORITHM CHOICE: GRADIENT BOOSTING ===")

justification = """
Why Gradient Boosting for Credit Risk?

1. NON-LINEAR RELATIONSHIPS
   - Can capture complex, non-linear patterns automatically
   - Addresses the V-shaped residual pattern from logistic regression
   - No need to manually specify transformations or interactions

2. INTERACTION EFFECTS
   - Automatically discovers feature interactions
   - E.g., effect of ROI may depend on debt level
   - Tree-based splits naturally capture these

3. ROBUST TO OUTLIERS
   - Tree splits are based on ordering, not absolute values
   - Less sensitive to extreme financial ratio values

4. FEATURE IMPORTANCE
   - Built-in feature importance measures
   - Helps validate business intuition
   - Can guide future feature engineering

5. PROVEN TRACK RECORD
   - Widely used in credit scoring (FICO, banks)
   - Strong performance on tabular data
   - Handles mixed feature types well

6. INTERPRETABILITY (via SHAP)
   - SHAP values provide local explanations
   - Can explain individual predictions to credit officers
   - Regulatory compliance (model explainability)
"""

print(justification)

# ============================================================================
# Model Configuration
# ============================================================================

print("\n=== MODEL CONFIGURATION ===")

# We'll use the SAME features as logistic regression for fair comparison
# Final features
final_features = [
    'Pre-Tax Profit Margin',
    'Long-term Debt / Capital',
    'ROI - Return On Investment',
    'Current Ratio',
    'Gross Margin'
]
print(f"\nFeatures ({len(final_features)}):")
for i, feat in enumerate(final_features, 1):
    print(f"  {i}. {feat}")

# Note: We use UNSCALED data for tree-based models
# (scaling doesn't help trees, they split on feature order)
print("\n  Using unscaled features (tree-based models don't require scaling)")

# Load Data
data_path = "../data/corporateCreditRatingWithFinancialRatios.csv"

df_model = pd.read_csv(data_path)

X = df_model[final_features]
y = df_model['Binary Rating']

# Split: 70% train, 30% test (stratified to maintain class balance)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,   # For Reproducability
    stratify=y         # Maintain class proportions
)

X_train_gb = X_train.copy()
X_test_gb = X_test.copy()
y_train_gb = y_train.copy()
y_test_gb = y_test.copy()

print(f"\nTraining set: {X_train_gb.shape}")
print(f"Test set: {X_test_gb.shape}")


# ==============================================================================
# ==============================================================================
#    Hyperparameter Selection & Cross-Validation
# ==============================================================================
# ==============================================================================
print("\n=== STEP 2: HYPERPARAMETER TUNING & CROSS-VALIDATION ===")

# Define hyperparameters
# We'll use reasonable defaults with some tuning
gb_params = {
    'n_estimators': 100,          # Number of boosting stages (trees)
    'learning_rate': 0.1,         # Shrinkage parameter
    'max_depth': 3,               # Maximum depth of trees (prevent overfitting)
    'min_samples_split': 20,      # Minimum samples to split a node
    'min_samples_leaf': 10,       # Minimum samples in leaf node
    'subsample': 0.8,             # Fraction of samples for each tree (stochastic GB)
    'random_state': 42,           # Reproducibility
    'validation_fraction': 0.1,   # For early stopping
    'n_iter_no_change': 10,       # Early stopping patience
    'tol': 0.0001                 # Early stopping tolerance
}

print("\nHyperparameters:")
for param, value in gb_params.items():
    print(f"  {param}: {value}")

print("\n" + "-"*80)
print("Hyperparameter Rationale:")
print("-"*80)
print("""
n_estimators=100: Balance between performance and training time
learning_rate=0.1: Standard value; lower = more robust but slower
max_depth=3: Shallow trees prevent overfitting (common in boosting)
min_samples_split/leaf: Prevent overfitting to small groups
subsample=0.8: Stochastic gradient boosting (like bootstrap)
early_stopping: Stop if validation score doesn't improve for 10 iterations
""")

# ============================================================================
# Cross-Validation Strategy
# ============================================================================

print("\n=== CROSS-VALIDATION STRATEGY ===")

print("""
Using 5-Fold Stratified Cross-Validation on Training Set:
- Stratified: Maintains class balance in each fold
- 5 folds: Standard choice (balance between bias and variance)
- Metric: ROC-AUC (handles class imbalance well)

This provides robust estimate of model performance and detects overfitting.
""")

# Perform cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Performing 5-fold cross-validation...")
print("(This may take 1-2 minutes)\n")

# Create model for CV
gb_cv = GradientBoostingClassifier(**gb_params)

# CV scores
cv_scores = cross_val_score(gb_cv, X_train_gb, y_train_gb, 
                            cv=cv, scoring='roc_auc', n_jobs=-1)

print("Cross-Validation Results (AUC-ROC):")
print(f"  Fold 1: {cv_scores[0]:.4f}")
print(f"  Fold 2: {cv_scores[1]:.4f}")
print(f"  Fold 3: {cv_scores[2]:.4f}")
print(f"  Fold 4: {cv_scores[3]:.4f}")
print(f"  Fold 5: {cv_scores[4]:.4f}")
print(f"  " + "-"*30)
print(f"  Mean:   {cv_scores.mean():.4f}")
print(f"  Std:    {cv_scores.std():.4f}")

if cv_scores.std() < 0.02:
    print("\n  Low variance across folds - stable model")
elif cv_scores.std() < 0.05:
    print("\n  Acceptable variance across folds")
else:
    print("\n  High variance - model may be sensitive to data splits")




# ==============================================================================
# ==============================================================================
#    Train Final Model
# ==============================================================================
# ==============================================================================

print("\n=== STEP 3: TRAINING FINAL MODEL ===")

# Train on full training set
gb_model = GradientBoostingClassifier(**gb_params)

print("Training Gradient Boosting model on full training set...")
gb_model.fit(X_train_gb, y_train_gb)

print(f"\n  Model trained successfully")
print(f"  Number of boosting stages: {gb_model.n_estimators_}")
print(f"  Actual iterations: {len(gb_model.train_score_)}")

if len(gb_model.train_score_) < gb_params['n_estimators']:
    print(f"    Early stopping triggered after {len(gb_model.train_score_)} iterations")
else:
    print(f"  Model used all {gb_params['n_estimators']} estimators")

# Plot training progress
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(gb_model.train_score_) + 1), 
         gb_model.train_score_, 
         label='Training Score', linewidth=2)

# Note: gb_model doesn't expose validation score directly in this version
# We can only show training score
plt.xlabel('Number of Boosting Iterations', fontsize=11)
plt.ylabel('Training Score (Deviance)', fontsize=11)
plt.title('Gradient Boosting Training Progress', fontsize=12, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/gb_training_progress.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n  Training progress plot saved")




# ==============================================================================
# ==============================================================================
#    Predictions & Performance Metrics
# ==============================================================================
# ==============================================================================

print("\n=== STEP 4: PREDICTIONS & PERFORMANCE EVALUATION ===")

# Generate predictions
y_train_pred_gb = gb_model.predict(X_train_gb)
y_test_pred_gb = gb_model.predict(X_test_gb)

y_train_proba_gb = gb_model.predict_proba(X_train_gb)[:, 1]
y_test_proba_gb = gb_model.predict_proba(X_test_gb)[:, 1]

print("  Predictions generated")

# ============================================================================
# Performance Metrics (Same as Logistic Regression)
# ============================================================================

print("\n" + "="*80)
print("PERFORMANCE METRICS")
print("="*80)

# Accuracy
acc_train_gb = accuracy_score(y_train_gb, y_train_pred_gb)
acc_test_gb = accuracy_score(y_test_gb, y_test_pred_gb)

# AUC
auc_train_gb = roc_auc_score(y_train_gb, y_train_proba_gb)
auc_test_gb = roc_auc_score(y_test_gb, y_test_proba_gb)

# Average Precision
ap_train_gb = average_precision_score(y_train_gb, y_train_proba_gb)
ap_test_gb = average_precision_score(y_test_gb, y_test_proba_gb)

# Brier Score
brier_train_gb = brier_score_loss(y_train_gb, y_train_proba_gb)
brier_test_gb = brier_score_loss(y_test_gb, y_test_proba_gb)

# Log Loss
logloss_train_gb = log_loss(y_train_gb, y_train_proba_gb)
logloss_test_gb = log_loss(y_test_gb, y_test_proba_gb)

# Print summary
print("\n" + "-"*80)
print("GRADIENT BOOSTING PERFORMANCE")
print("-"*80)
print(f"{'Metric':<25} {'Training':>12} {'Test':>12} {'Difference':>12}")
print("-"*80)
print(f"{'Accuracy':<25} {acc_train_gb:>12.4f} {acc_test_gb:>12.4f} {acc_train_gb-acc_test_gb:>12.4f}")
print(f"{'AUC-ROC':<25} {auc_train_gb:>12.4f} {auc_test_gb:>12.4f} {auc_train_gb-auc_test_gb:>12.4f}")
print(f"{'Average Precision':<25} {ap_train_gb:>12.4f} {ap_test_gb:>12.4f} {ap_train_gb-ap_test_gb:>12.4f}")
print(f"{'Brier Score':<25} {brier_train_gb:>12.4f} {brier_test_gb:>12.4f} {brier_train_gb-brier_test_gb:>12.4f}")
print(f"{'Log Loss':<25} {logloss_train_gb:>12.4f} {logloss_test_gb:>12.4f} {logloss_train_gb-logloss_test_gb:>12.4f}")
print("-"*80)

# Overfitting check
if auc_train_gb - auc_test_gb < 0.05:
    print("\n  Good generalization (Train-Test AUC difference < 0.05)")
elif auc_train_gb - auc_test_gb < 0.10:
    print("\n  Acceptable generalization (Train-Test AUC difference < 0.10)")
else:
    print("\n  Possible overfitting (Train-Test AUC difference ≥ 0.10)")


# Classification Report
print("\n" + "="*80)
print("TEST SET CLASSIFICATION REPORT")
print("="*80)
print(classification_report(y_test_gb, y_test_pred_gb, 
                          target_names=['Non-IG', 'IG'], digits=4))

# Confusion Matrix
cm_test_gb = confusion_matrix(y_test_gb, y_test_pred_gb)
print("\nConfusion Matrix (Test Set):")
print("                Predicted")
print("                Non-IG    IG")
print(f"Actual Non-IG   {cm_test_gb[0,0]:6d}  {cm_test_gb[0,1]:6d}")
print(f"Actual IG       {cm_test_gb[1,0]:6d}  {cm_test_gb[1,1]:6d}")

# Save performance summary
gb_performance = pd.DataFrame({
    'Metric': ['Accuracy', 'AUC-ROC', 'Avg Precision', 'Brier Score', 'Log Loss'],
    'Training': [acc_train_gb, auc_train_gb, ap_train_gb, brier_train_gb, logloss_train_gb],
    'Test': [acc_test_gb, auc_test_gb, ap_test_gb, brier_test_gb, logloss_test_gb]
})
gb_performance.to_csv('../outputs/gb_performance.csv', index=False)
print("\n  Performance metrics saved to: outputs/gb_performance.csv")



# ==============================================================================
# ==============================================================================
#       Feature Importance
# ==============================================================================
# ==============================================================================

print("\n" + "="*80)
print("STEP 5: FEATURE IMPORTANCE ANALYSIS")
print("="*80)

# Extract feature importance
feature_importance = pd.DataFrame({
    'Feature': final_features,
    'Importance': gb_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance (Gradient Boosting):")
print(feature_importance.to_string(index=False))

# Visualize
plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_importance)))
bars = plt.barh(feature_importance['Feature'], 
                feature_importance['Importance'],
                color=colors)
plt.xlabel('Importance Score', fontsize=12)
plt.title('Feature Importance: Gradient Boosting Model', 
         fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()  # Highest importance at top
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('../outputs/gb_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# Compare to logistic regression coefficients
print("\n" + "-"*80)
print("COMPARISON: GB Importance vs Logistic Regression Coefficients")
print("-"*80)






# ==============================================================================
# ==============================================================================
#       SHAP Analysis
# ==============================================================================
# ==============================================================================

print("\n" + "="*80)
print("STEP 6: SHAP ANALYSIS - LOCAL EXPLANATIONS")
print("="*80)

print("\nCalculating SHAP values...")
print("(This may take 2-3 minutes for TreeExplainer)\n")

# Create SHAP explainer
# Use TreeExplainer for gradient boosting (fast and exact)
explainer = shap.TreeExplainer(gb_model)

# Calculate SHAP values for test set
shap_values = explainer.shap_values(X_test_gb)

# For binary classification, shap_values might be a list [class0, class1]
# We want class 1 (IG)
if isinstance(shap_values, list):
    shap_values_ig = shap_values[1]
else:
    shap_values_ig = shap_values

print("  SHAP values calculated")

# ============================================================================
# Global Feature Importance (SHAP-based)
# ============================================================================

print("\n=== SHAP-Based Feature Importance (Test Set) ===")

shap_importance = pd.DataFrame({
    'Feature': final_features,
    'Mean_Abs_SHAP': np.abs(shap_values_ig).mean(axis=0)
}).sort_values('Mean_Abs_SHAP', ascending=False)

print(shap_importance.to_string(index=False))

# Summary plot (global importance)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_ig, X_test_gb, 
                 feature_names=final_features,
                 plot_type="bar", show=False)
plt.title('SHAP Feature Importance (Mean |SHAP value|)', 
         fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/shap_importance_bar.png', dpi=300, bbox_inches='tight')
plt.show()

# Summary plot (detailed - shows distribution)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_ig, X_test_gb, 
                 feature_names=final_features, show=False)
plt.title('SHAP Summary Plot (Feature Impact Distribution)', 
         fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/shap_summary_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n  SHAP summary plots saved")

# ============================================================================
# Local Explanation - Individual Predictions
# ============================================================================

print("\n=== LOCAL EXPLANATION: INDIVIDUAL COMPANY EXAMPLES ===")

# Select interesting examples
# 1. High probability IG (should be IG)
# 2. Low probability IG (should be non-IG)
# 3. Borderline case (around 0.5)

test_indices = X_test_gb.index

# Find examples
high_prob_ig = test_indices[np.argmax(y_test_proba_gb)]
low_prob_ig = test_indices[np.argmin(y_test_proba_gb)]
borderline = test_indices[np.argmin(np.abs(y_test_proba_gb - 0.5))]

examples = [
    (high_prob_ig, "High Probability IG"),
    (low_prob_ig, "Low Probability IG (Non-IG)"),
    (borderline, "Borderline Case")
]

for idx, description in examples:
    test_loc = X_test_gb.index.get_loc(idx)
    actual = "IG" if y_test_gb.iloc[test_loc] == 1 else "Non-IG"
    predicted_prob = y_test_proba_gb[test_loc]
    
    print(f"\n{description}:")
    print(f"  Index: {idx}")
    print(f"  Actual: {actual}")
    print(f"  Predicted Probability (IG): {predicted_prob:.3f}")
    print(f"  Features:")
    for feat in final_features:
        print(f"    {feat}: {X_test_gb.loc[idx, feat]:.3f}")

# Create waterfall plots for these examples
print("\nGenerating SHAP waterfall plots for example cases...")


for idx, description in examples:
    test_loc = X_test_gb.index.get_loc(idx)
    actual = "IG" if y_test_gb.iloc[test_loc] == 1 else "Non-IG"
    predicted_prob = y_test_proba_gb[test_loc]
    
    # Create individual figure
    plt.figure(figsize=(10, 6))
    
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values_ig[test_loc],
            base_values=explainer.expected_value,
            data=X_test_gb.iloc[test_loc].values,
            feature_names=final_features
        ),
        show=False
    )
    
    # Add subtitle with key info
    plt.title(f'{description}\nActual: {actual} | Predicted P(IG): {predicted_prob:.3f}',
             fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # Save with descriptive filename
    filename = description.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(f'../outputs/shap_waterfall_{filename}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"    Saved: shap_waterfall_{filename}.png")

print("\n  SHAP waterfall plots saved")



# ==============================================================================
# ==============================================================================
#         ROC & PR Curves
# ==============================================================================
# ==============================================================================


print("\n=== STEP 7: ROC & PR CURVES - MODEL COMPARISON ===")

# ROC Curves
# fpr_logit, tpr_logit, _ = roc_curve(y_test, y_test_proba)
fpr_gb, tpr_gb, _ = roc_curve(y_test_gb, y_test_proba_gb)

plt.figure(figsize=(12, 5))

# ROC
plt.subplot(1, 2, 1)
# plt.plot(fpr_logit, tpr_logit, label=f'Logistic (AUC={auc_test:.3f})', linewidth=2)
plt.plot(fpr_gb, tpr_gb, label=f'Gradient Boost (AUC={auc_test_gb:.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.grid(alpha=0.3)

# PR Curve
plt.subplot(1, 2, 2)
# prec_logit, rec_logit, _ = precision_recall_curve(y_test, y_test_proba)
prec_gb, rec_gb, _ = precision_recall_curve(y_test_gb, y_test_proba_gb)
# plt.plot(rec_logit, prec_logit, label=f'Logistic (AP={ap_test:.3f})', linewidth=2)
plt.plot(rec_gb, prec_gb, label=f'Gradient Boost (AP={ap_test_gb:.3f})', linewidth=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/model_comparison_curves.png', dpi=300, bbox_inches='tight')
plt.show()



#######
# GB Residual Check

print("\n=== STEP 8: GB RESIDUAL ANALYSIS ===")

# Calculate residuals
pearson_res_gb = (y_test_gb - y_test_proba_gb) / np.sqrt(y_test_proba_gb * (1 - y_test_proba_gb))

# Quick stats
print(f"Mean residual: {pearson_res_gb.mean():.4f}")
print(f"Std residual: {pearson_res_gb.std():.4f}")
large_res_gb = (np.abs(pearson_res_gb) > 2).sum()
print(f"Large residuals (|r|>2): {large_res_gb} ({100*large_res_gb/len(y_test_gb):.1f}%)")

# Plot - filtered
mask = np.abs(pearson_res_gb) < np.percentile(np.abs(pearson_res_gb), 99)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Residuals vs fitted
axes[0].scatter(y_test_proba_gb[mask], pearson_res_gb[mask], alpha=0.4, s=15)
axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
axes[0].set_xlabel('Predicted Probability')
axes[0].set_ylabel('Pearson Residuals')
axes[0].set_title('GB: Residuals vs Fitted (V-pattern fixed?)')
axes[0].grid(alpha=0.3)

# Distribution
axes[1].hist(pearson_res_gb[mask], bins=50, edgecolor='black', alpha=0.7)
axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Pearson Residuals')
axes[1].set_ylabel('Frequency')
axes[1].set_title('GB: Residual Distribution')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../outputs/gb_residuals.png', dpi=300, bbox_inches='tight')
plt.show()




# ==============================================================================
# ==============================================================================
#              Saev GB Results
# ==============================================================================
# ==============================================================================


print("\n=== SAVING GRADIENT BOOSTING RESULTS ===")

import pickle

gb_results = {
    # Model
    'model': gb_model,
    
    # Predictions
    'y_test_proba_gb': y_test_proba_gb,
    'y_test_pred_gb': y_test_pred_gb,
    'y_train_proba_gb': y_train_proba_gb,
    'y_train_pred_gb': y_train_pred_gb,
    
    # Performance metrics
    'auc_test_gb': auc_test_gb,
    'auc_train_gb': auc_train_gb,
    'acc_test_gb': acc_test_gb,
    'acc_train_gb': acc_train_gb,
    'ap_test_gb': ap_test_gb,
    'brier_test_gb': brier_test_gb,
    'cv_scores': cv_scores,
    
    # Data indices
    'X_test_gb': X_test_gb,
    'y_test_gb': y_test_gb,
    'test_indices': X_test_gb.index.tolist(),
    
    # Features
    'final_features': final_features
}

with open('../outputs/gb_results.pkl', 'wb') as f:
    pickle.dump(gb_results, f)

print("  GB results saved to: outputs/gb_results.pkl")