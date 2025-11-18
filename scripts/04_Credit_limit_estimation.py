
print("\n=== LOADING GRADIENT BOOSTING MODEL & RESULTS ===")

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load GB results
try:
    with open('../outputs/gb_results.pkl', 'rb') as f:
        gb_results = pickle.load(f)
    
    # Extract what we need
    gb_model = gb_results['model']
    y_test_proba_gb = gb_results['y_test_proba_gb']
    y_test_gb = gb_results['y_test_gb']
    X_test_gb = gb_results['X_test_gb']
    final_features = gb_results['final_features']
    auc_test_gb = gb_results['auc_test_gb']
    
    print("  GB model and results loaded successfully")
    print(f"  Model type: {type(gb_model).__name__}")
    print(f"  Test AUC: {auc_test_gb:.4f}")
    print(f"  Test set size: {len(X_test_gb)}")
    print(f"  Features: {final_features}")
    
except FileNotFoundError:
    print("  GB results file not found!")
    print("   Please run Task 3 (GB training) script first")
    raise


# ==============================================================================


print("="*80)
print("TASK 4: CONCEPTUAL CREDIT LIMIT ESTIMATION")
print("="*80)

print("\n=== ALLOCATION METHODOLOGY ===")

methodology = """
APPROACH: Risk-Adjusted Proportional Allocation

CONCEPT:
Allocate credit limits proportional to predicted creditworthiness (IG 
probability), ensuring:
1. Higher IG probability → Higher credit limit
2. Total allocation = €100M
3. Minimum/maximum limits for diversification

FORMULA:
Credit Limit_i = Base × (IG_Probability_i / Avg_IG_Probability) × Adjustment

Where:
- Base = €100M / Number of Companies (equal starting point)
- IG_Probability_i = Model's predicted P(IG) for company i
- Avg_IG_Probability = Average P(IG) across all companies
- Adjustment = Scaling factor to ensure sum = €100M

RATIONALE:
- Simple, transparent, model-based
- Directly uses model output (IG probability)
- Companies with 2x average IG probability get ~2x average limit
- Easy to explain to credit committees
- Respects total budget constraint

LIMITATIONS:
- Ignores company size (revenue, assets)
- Ignores loan purpose and structure
- No industry concentration limits
- No relationship/strategic considerations
"""

print(methodology)

# ============================================================================
# Implementation
# ============================================================================

print("\n=== CREDIT LIMIT CALCULATION ===")

# Use Gradient Boosting predictions (champion model)
# Apply to FULL dataset (in practice, would be loan applicants)

# For demonstration, use test set
n_companies = len(X_test_gb)
total_budget = 100_000_000  # €100M

# Method 1: Proportional to IG probability
ig_prob = y_test_proba_gb

# Calculate base allocation (equal split)
base_allocation = total_budget / n_companies

# Risk-adjusted allocation (proportional to IG probability)
# Companies with IG prob = average get base allocation
# Higher prob → higher allocation
avg_ig_prob = ig_prob.mean()

# Raw proportional allocation
raw_allocation = base_allocation * (ig_prob / avg_ig_prob)

# Apply floor and ceiling for diversification
min_limit = 5_000   # €50k minimum (diversification)
max_limit = 2_000_000  # €2M maximum (concentration risk)

# Clip allocations
clipped_allocation = np.clip(raw_allocation, min_limit, max_limit)

# Rescale to exactly €100M
scaling_factor = total_budget / clipped_allocation.sum()
final_allocation = clipped_allocation * scaling_factor

# Create results dataframe
allocation_df = pd.DataFrame({
    'Company_Index': X_test_gb.index,
    'IG_Probability': ig_prob,
    'Actual_IG': y_test_gb.values,
    'Raw_Allocation_EUR': raw_allocation,
    'Final_Allocation_EUR': final_allocation
})

allocation_df = allocation_df.sort_values('Final_Allocation_EUR', ascending=False)

print(f"\nTotal Budget: €{total_budget:,.0f}")
print(f"Number of Companies: {n_companies}")
print(f"Average Allocation: €{total_budget/n_companies:,.0f}")
print(f"Actual Total Allocated: €{final_allocation.sum():,.0f}")
print(f"\nAllocation Range:")
print(f"  Minimum: €{final_allocation.min():,.0f}")
print(f"  Maximum: €{final_allocation.max():,.0f}")
print(f"  Median: €{np.median(final_allocation):,.0f}")

# Show top and bottom allocations
print("\n=== TOP 10 CREDIT LIMITS ===")
print(allocation_df.head(10).to_string(index=False))

print("\n=== BOTTOM 10 CREDIT LIMITS ===")
print(allocation_df.tail(10).to_string(index=False))

# Save
allocation_df.to_csv('../outputs/credit_limit_allocation.csv', index=False)
print("\n  Saved to: outputs/credit_limit_allocation.csv")


# ==============================================================================
# ==============================================================================
#     Analysis and Visualisation
# ==============================================================================
# ==============================================================================

print("="*80)
print("THRESHOLD-BASED CREDIT LIMIT ALLOCATION")
print("="*80)

print("\n=== USING LOADED GB TEST SET DATA ===")

# Use the data already loaded from GB results
n_companies = len(X_test_gb)
ig_prob = y_test_proba_gb  # Already have this from GB results
actual_ig = y_test_gb.values  # Already have this

print(f"Using test set: {n_companies} companies")
print(f"Mean IG probability: {ig_prob.mean():.3f}")
print(f"Actual IG rate: {100*actual_ig.mean():.1f}%")

# ============================================================================
# Parameters
# ============================================================================

IG_THRESHOLD = 0.5  # Adjust as needed
MIN_CREDIT_LIMIT = 10_000  # €10k minimum
MAX_CREDIT_LIMIT = 500_000  # €500k maximum
total_budget = 100_000_000  # €100M

print(f"\nPARAMETERS:")
print(f"  IG Probability Threshold: {IG_THRESHOLD:.2f}")
print(f"  Minimum Credit Limit: €{MIN_CREDIT_LIMIT:,}")
print(f"  Maximum Credit Limit: €{MAX_CREDIT_LIMIT:,}")
print(f"  Total Budget: €{total_budget:,}")

# ============================================================================
# Step 1: Identify Eligible Companies
# ============================================================================

print("\n=== STEP 1: CREDIT APPROVAL DECISION ===")

approved = ig_prob >= IG_THRESHOLD
rejected = ig_prob < IG_THRESHOLD

n_approved = approved.sum()
n_rejected = rejected.sum()

print(f"\nApproved (IG prob ≥ {IG_THRESHOLD}): {n_approved} companies ({100*n_approved/n_companies:.1f}%)")
print(f"Rejected (IG prob < {IG_THRESHOLD}): {n_rejected} companies ({100*n_rejected/n_companies:.1f}%)")

if n_approved == 0:
    print("\n   WARNING: No companies meet threshold! Lower the threshold.")
    IG_THRESHOLD = 0.3
    approved = ig_prob >= IG_THRESHOLD
    n_approved = approved.sum()
    print(f"\nAdjusted threshold to {IG_THRESHOLD} → {n_approved} companies approved")

# ============================================================================
# Step 2: Allocate Among Approved Companies
# ============================================================================

print("\n=== STEP 2: RISK-ADJUSTED ALLOCATION (APPROVED COMPANIES ONLY) ===")

approved_probs = ig_prob[approved]
approved_actual = actual_ig[approved]

avg_approved_prob = approved_probs.mean()
base_approved = total_budget / n_approved

proportional_alloc = base_approved * (approved_probs / avg_approved_prob)
capped_alloc = np.clip(proportional_alloc, MIN_CREDIT_LIMIT, MAX_CREDIT_LIMIT)

scaling_factor = total_budget / capped_alloc.sum()
final_approved_alloc = capped_alloc * scaling_factor

print(f"\nAllocation Statistics (Approved Companies):")
print(f"  Mean: €{final_approved_alloc.mean():,.0f}")
print(f"  Median: €{np.median(final_approved_alloc):,.0f}")
print(f"  Std Dev: €{final_approved_alloc.std():,.0f}")
print(f"  Min: €{final_approved_alloc.min():,.0f}")
print(f"  Max: €{final_approved_alloc.max():,.0f}")

# ============================================================================
# Step 3: Create Full Allocation Dataset
# ============================================================================

print("\n=== STEP 3: FINAL ALLOCATION TABLE ===")

final_allocation_threshold = np.zeros(n_companies)
final_allocation_threshold[approved] = final_approved_alloc

allocation_threshold_df = pd.DataFrame({
    'Company_Index': X_test_gb.index,
    'IG_Probability': ig_prob,
    'Actual_IG': actual_ig,
    'Approved': approved,
    'Allocation_EUR': final_allocation_threshold
}).sort_values('Allocation_EUR', ascending=False)

print("\n=== Allocation by Approval Status ===")
summary = allocation_threshold_df.groupby('Approved').agg({
    'Allocation_EUR': ['count', 'sum', 'mean', 'median', 'min', 'max']
})
print(summary)

print("\n=== Approved vs Actual Credit Quality ===")
contingency = pd.crosstab(
    allocation_threshold_df['Actual_IG'], 
    allocation_threshold_df['Approved'],
    margins=True
)
contingency.index = ['Actual Non-IG', 'Actual IG', 'Total']
contingency.columns = ['Rejected', 'Approved', 'Total']
print(contingency)

# Calculate errors
false_negatives = ((actual_ig == 1) & (~approved)).sum()
false_positives = ((actual_ig == 0) & (approved)).sum()
type1_error = false_negatives / (actual_ig == 1).sum()
type2_error = false_positives / (actual_ig == 0).sum()

print(f"\n=== Decision Errors ===")
print(f"Type I Error (reject IG): {false_negatives} ({100*type1_error:.1f}%)")
print(f"Type II Error (approve Non-IG): {false_positives} ({100*type2_error:.1f}%)")

allocation_threshold_df.to_csv('../outputs/credit_limit_allocation_threshold.csv', index=False)
print("\n  Saved to: outputs/credit_limit_allocation_threshold.csv")

# ============================================================================
# Visualizations
# ============================================================================

print("\n=== CREATING VISUALIZATIONS ===")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Allocation vs IG Probability
approved_mask = allocation_threshold_df['Approved'] == True
rejected_mask = allocation_threshold_df['Approved'] == False

axes[0, 0].scatter(allocation_threshold_df[approved_mask]['IG_Probability'],
                   allocation_threshold_df[approved_mask]['Allocation_EUR']/1000,
                   alpha=0.6, s=30, c='green', label='Approved')
axes[0, 0].scatter(allocation_threshold_df[rejected_mask]['IG_Probability'],
                   allocation_threshold_df[rejected_mask]['Allocation_EUR']/1000,
                   alpha=0.6, s=30, c='red', label='Rejected')
axes[0, 0].axvline(IG_THRESHOLD, color='black', linestyle='--', linewidth=2, 
                   label=f'Threshold ({IG_THRESHOLD})')
axes[0, 0].set_xlabel('IG Probability', fontsize=11)
axes[0, 0].set_ylabel('Credit Limit (€ thousands)', fontsize=11)
axes[0, 0].set_title('Credit Limit vs IG Probability\n(Binary Threshold)', 
                     fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# Plot 2: Distribution
approved_allocs = allocation_threshold_df[approved_mask]['Allocation_EUR']
axes[0, 1].hist(approved_allocs/1000, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 1].axvline(np.median(approved_allocs)/1000, color='red', 
                   linestyle='--', linewidth=2, label='Median')
axes[0, 1].set_xlabel('Credit Limit (€ thousands)', fontsize=11)
axes[0, 1].set_ylabel('Number of Companies', fontsize=11)
axes[0, 1].set_title('Distribution of Credit Limits\n(Approved Only)', 
                     fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# Plot 3: By actual quality
approved_df = allocation_threshold_df[approved_mask]
if (approved_df['Actual_IG']==0).sum() > 0 and (approved_df['Actual_IG']==1).sum() > 0:
    ig_allocs = [
        approved_df[approved_df['Actual_IG']==0]['Allocation_EUR'].values/1000,
        approved_df[approved_df['Actual_IG']==1]['Allocation_EUR'].values/1000
    ]
    bp = axes[1, 0].boxplot(ig_allocs, labels=['Non-IG\n(Approved)', 'IG\n(Approved)'], 
                            patch_artist=True)
    bp['boxes'][0].set_facecolor('lightcoral')
    bp['boxes'][1].set_facecolor('lightgreen')
axes[1, 0].set_ylabel('Credit Limit (€ thousands)', fontsize=11)
axes[1, 0].set_title('Limits by Actual Quality\n(Approved)', fontsize=12, fontweight='bold')
axes[1, 0].grid(alpha=0.3, axis='y')

# Plot 4: Confusion matrix
confusion_data = [
    [((actual_ig == 1) & (~approved)).sum(), ((actual_ig == 1) & (approved)).sum()],
    [((actual_ig == 0) & (~approved)).sum(), ((actual_ig == 0) & (approved)).sum()]
]
im = axes[1, 1].imshow(confusion_data, cmap='RdYlGn', aspect='auto', alpha=0.7)
for i in range(2):
    for j in range(2):
        text = axes[1, 1].text(j, i, confusion_data[i][j], 
                              ha='center', va='center', fontsize=20, fontweight='bold')
axes[1, 1].set_xticks([0, 1])
axes[1, 1].set_yticks([0, 1])
axes[1, 1].set_xticklabels(['Rejected', 'Approved'])
axes[1, 1].set_yticklabels(['Actual IG', 'Actual Non-IG'])
axes[1, 1].set_xlabel('Model Decision', fontsize=11)
axes[1, 1].set_ylabel('True Status', fontsize=11)
axes[1, 1].set_title('Approval Decision Matrix', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('../outputs/credit_limit_threshold_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("  Visualizations saved")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*80)
print("THRESHOLD ALLOCATION SUMMARY")
print("="*80)

print(f"""
DECISION PARAMETERS:
  IG Probability Threshold: {IG_THRESHOLD}

PORTFOLIO:
  Total Companies: {n_companies:,}
  Approved: {n_approved:,} ({100*n_approved/n_companies:.1f}%)
  Rejected: {n_rejected:,} ({100*n_rejected/n_companies:.1f}%)

ALLOCATION:
  Total Budget: €{total_budget:,}
  Avg per Approved: €{final_approved_alloc.mean():,.0f}
  Range: €{final_approved_alloc.min():,.0f} - €{final_approved_alloc.max():,.0f}

DECISION QUALITY:
  Precision: {100*((actual_ig==1) & approved).sum()/n_approved:.1f}%
  Recall: {100*((actual_ig==1) & approved).sum()/(actual_ig==1).sum():.1f}%
  False Positives: {false_positives}
  False Negatives: {false_negatives}

PORTFOLIO IG RATE:
  Approved Companies: {100*approved_actual.mean():.1f}%
  All Companies: {100*actual_ig.mean():.1f}%
  Improvement: {100*(approved_actual.mean() - actual_ig.mean()):.1f} pp
""")

print("="*80)