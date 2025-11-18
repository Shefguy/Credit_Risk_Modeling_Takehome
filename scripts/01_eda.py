import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Set seaborn style
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.1)
sns.set_palette("husl")

# Load data
data_path = "../data/corporateCreditRatingWithFinancialRatios.csv"

df = pd.read_csv(data_path)

# Define financial ratios
financial_ratios = ['Current Ratio', 'Long-term Debt / Capital', 'Debt/Equity Ratio',
                   'Gross Margin', 'Operating Margin', 'EBIT Margin', 'EBITDA Margin',
                   'Pre-Tax Profit Margin', 'Net Profit Margin', 'Asset Turnover',
                   'ROE - Return On Equity', 'Return On Tangible Equity',
                   'ROA - Return On Assets', 'ROI - Return On Investment',
                   'Operating Cash Flow Per Share', 'Free Cash Flow Per Share']

print(f"Number of financial ratios: {len(financial_ratios)}")
print(f"\nDataset shape: {df.shape}")

# Check missing values
missing = df[financial_ratios].isnull().sum()
# no missing values

# Summary statistics for all ratios
print("\n=== Summary Statistics ===")
summary_stats = df[financial_ratios].describe().T
summary_stats['IQR'] = summary_stats['75%'] - summary_stats['25%']
print(summary_stats)

# Class balance
print("\n=== Target Variable Distribution ===")
print(df['Binary Rating'].value_counts())
print(f"\nInvestment Grade: {df['Binary Rating'].sum()} ({100*df['Binary Rating'].mean():.1f}%)")
print(f"Sub-Investment Grade: {(~df['Binary Rating'].astype(bool)).sum()} ({100*(1-df['Binary Rating'].mean()):.1f}%)")

# Visualize class balance
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Binary Rating', palette=['red', 'green'])
plt.xticks([0, 1], ['Sub-Investment\nGrade', 'Investment\nGrade'])
plt.xlabel('Credit Quality')
plt.ylabel('Number of Companies')
plt.title('Distribution of Investment Grade Classification')
for i, v in enumerate(df['Binary Rating'].value_counts().sort_index()):
    plt.text(i, v + 50, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.show()



# Function to winsorize data for plotting
# Outliers obscure the plots
def winsorize_for_plot(series, lower_percentile=1, upper_percentile=99):
    """
    Cap extreme values at specified percentiles for visualization.
    Does not modify the original data.
    """
    lower_bound = series.quantile(lower_percentile / 100)
    upper_bound = series.quantile(upper_percentile / 100)
    return series.clip(lower=lower_bound, upper=upper_bound)

# Create winsorized version of ratios for plotting
df_plot = df[financial_ratios + ['Binary Rating']].copy()
for col in financial_ratios:
    df_plot[col] = winsorize_for_plot(df[col], lower_percentile=1, upper_percentile=99)

print("Original data preserved in 'df', winsorized data for plots in 'df_plot'")

# Reshape winsorized data to long format
df_long_clean = df_plot[financial_ratios].melt(var_name='Ratio', value_name='Value')

# Create grid of histograms with cleaner x-axis
g = sns.FacetGrid(df_long_clean, col='Ratio', col_wrap=4, height=3.5, 
                  sharex=False, sharey=False)
g.map(sns.histplot, 'Value', kde=True, color='steelblue', bins=40)
g.set_titles("{col_name}", size=10, weight='bold')
g.set_axis_labels("Value (winsorized at 1-99%)", "Frequency")
plt.tight_layout()
plt.savefig('../outputs/ratio_distributions_clean.png', dpi=300, bbox_inches='tight')
plt.show()


# Box plots with winsorized data
g = sns.FacetGrid(df_long_clean, col='Ratio', col_wrap=4, height=3.5,
                  sharex=False, sharey=False)
g.map(sns.boxplot, 'Value', color='lightblue')
g.set_titles("{col_name}", size=10, weight='bold')
g.set_axis_labels("Value (1-99 percentile)", "")
plt.tight_layout()
plt.savefig('../outputs/ratio_boxplots_clean.png', dpi=300, bbox_inches='tight')
plt.show()

# Note: Still report outliers from original data
print("\n=== Outliers (beyond 3 standard deviations) - from ORIGINAL data ===")
for col in financial_ratios:
    mean = df[col].mean()
    std = df[col].std()
    outliers = df[(df[col] > mean + 3*std) | (df[col] < mean - 3*std)]
    if len(outliers) > 0:
        print(f"{col}: {len(outliers)} outliers ({100*len(outliers)/len(df):.1f}%)")

# Prepare winsorized data in long format with IG status
df_long_ig_clean = df_plot[financial_ratios + ['Binary Rating']].melt(id_vars=['Binary Rating'],
                                                             var_name='Ratio', 
                                                             value_name='Value')

# Box plots comparing IG vs Non-IG with cleaner scales
g = sns.FacetGrid(df_long_ig_clean, col='Ratio', col_wrap=4, height=3.5,
                  sharex=False, sharey=False)
g.map(sns.boxplot, 'Binary Rating', 'Value', order=[0, 1], 
      palette=['lightcoral', 'lightgreen'])
g.set_titles("{col_name}", size=10, weight='bold')
g.set_axis_labels("Investment Grade", "Value (1-99 percentile)")
# Relabel x-ticks
for ax in g.axes.flat:
    ax.set_xticklabels(['Non-IG', 'IG'])
plt.tight_layout()
plt.savefig('../outputs/ig_comparison_boxplots_clean.png', dpi=300, bbox_inches='tight')
plt.show()



# Violin plots for key ratios with winsorized data
# These key ratios were chosen based on intuition
key_ratios = ['Current Ratio', 'Debt/Equity Ratio', 'ROA - Return On Assets',
              'ROE - Return On Equity', 'Net Profit Margin', 'Free Cash Flow Per Share']

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, col in enumerate(key_ratios):
    sns.violinplot(data=df_plot, x='Binary Rating', y=col, ax=axes[i],
                   palette=['lightcoral', 'lightgreen'], hue='Binary Rating',
                   split=True, gap=0.1)
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_xlabel('Investment Grade')
    axes[i].set_ylabel('Value (1-99 percentile)')
    axes[i].set_xticklabels(['Non-IG', 'IG'])

plt.tight_layout()
plt.savefig('../outputs/ig_comparison_violins_clean.png', dpi=300, bbox_inches='tight')
plt.show()


# Pair plot with winsorized data
key_ratios_pairplot = ['Current Ratio', 'Debt/Equity Ratio', 
                       'Net Profit Margin', 'ROA - Return On Assets',
                       'Free Cash Flow Per Share']

pairplot_df = df_plot[key_ratios_pairplot + ['Binary Rating']].copy()
pairplot_df['Binary Rating'] = pairplot_df['Binary Rating'].map({0: 'Non-IG', 1: 'IG'})

g = sns.pairplot(pairplot_df, hue='Binary Rating', diag_kind='kde',
                 palette={'Non-IG': 'lightcoral', 'IG': 'lightgreen'},
                 plot_kws={'alpha': 0.6, 's': 20},
                 diag_kws={'alpha': 0.7, 'linewidth': 2})
g.fig.suptitle('Pair Plot of Key Financial Ratios (1-99 percentile)', 
               y=1.02, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/pairplot_clean.png', dpi=300, bbox_inches='tight')
plt.show()

# result:
# only `Net Profit Margin` and `ROA` show a clear *separation*.
# These variables however also show a clear *correlation*.


# verifying the correlation between `Net Profit Margin` and `ROA`

# Check the correlation between these two key ratios:
print("\n=== Correlation Analysis: Key Predictive Ratios ===")
print(f"Net Profit Margin vs ROA correlation: {df['Net Profit Margin'].corr(df['ROA - Return On Assets']):.3f}")

# Check if they provide redundant information
from sklearn.metrics import mutual_info_score

# For the IG classification, which one is more informative?
print("\n=== Indivudual Predictive Power ===")

# Simple correlation with target
print(f"Net Profit Margin vs IG: {df['Net Profit Margin'].corr(df['Binary Rating']):.3f}")
print(f"ROA vs IG: {df['ROA - Return On Assets'].corr(df['Binary Rating']):.3f}")

# Compare means by group
print("\n=== Mean Values by Group ===")
print("Net Profit Margin:")
print(df.groupby('Binary Rating')['Net Profit Margin'].mean())
print("\nROA - Return On Assets:")
print(df.groupby('Binary Rating')['ROA - Return On Assets'].mean())


################################################################################

# Let's test if the "less visual" ratios still have statistical significance

from scipy import stats

print("\n=== Statistical Tests: Which Ratios Truly Differ? ===")
print("\nMann-Whitney U test (non-parametric):")
print("Ratio                          | Mean(Non-IG) | Mean(IG) | p-value   | Effect Size")
print("-" * 85)

for col in key_ratios_pairplot:
    ig_data = ig_data = df[df['Binary Rating'] == 1][col].dropna()
    non_ig_data = df[df['Binary Rating'] == 0][col].dropna()

    # Statistical test
    statistic, pvalue = stats.mannwhitneyu(ig_data, non_ig_data, alternative='two-sided')

    # Effect size (Cohen's d)
    mean_ig = ig_data.mean()
    mean_non_ig = non_ig_data.mean()
    pooled_std = np.sqrt((ig_data.std()**2 + non_ig_data.std()**2) / 2)
    cohens_d = (mean_ig - mean_non_ig) / pooled_std
    sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
    print(f"{col:30} | {mean_non_ig:12.3f} | {mean_ig:8.3f} | {pvalue:9.6f} | {cohens_d:6.3f} {sig}")

print("\nEffect Size Guide: |d| < 0.2 = small, 0.5 = medium, 0.8 = large")


################################################################################

# Maybe these 5 ratios aren't the best predictors!
# Let's test ALL ratios and pick the best ones

print("\n=== Testing All Financial Ratios for Separation ===")
separation_scores = []
for col in financial_ratios:
    ig_data = df[df['Binary Rating'] == 1][col].dropna()
    non_ig_data = df[df['Binary Rating'] == 0][col].dropna()

    if len(ig_data) > 0 and len(non_ig_data) > 0:
        # Cohen's d as separation metric
        cohens_d = (ig_data.mean() - non_ig_data.mean()) / np.sqrt((ig_data.std()**2) / 2)

        # Statistical test
        _, pvalue = stats.mannwhitneyu(ig_data, non_ig_data, alternative='two-sided')

        separation_scores.append({
            'Ratio': col,
            'Cohens_d': abs(cohens_d),
            'p_value': pvalue,
            'Mean_Diff': ig_data.mean() - non_ig_data.mean()
        })

sep_df = pd.DataFrame(separation_scores).sort_values('Cohens_d', ascending=False)
print("\n=== Top ratios by Separation (Effect Size) ===")
print(sep_df)



################################################################################

# Select top predictors by effet size
top_ratios = sep_df.head(5)['Ratio'].tolist()

print(f"\n=== Creating Pair Plot with Top 5 Predictive Ratios ===")
print(top_ratios)

# Create new pair plot with these ratios
pairplot_df_new = df_plot[top_ratios + ['Binary Rating']].copy()
pairplot_df_new['Binary Rating'] = pairplot_df_new['Binary Rating'].map({0: 'Non-IG', 1: 'IG'})

g = sns.pairplot(pairplot_df_new, hue='Binary Rating', diag_kind='kde',
                 palette={'Non-IG': 'lightcoral', 'IG': 'lightgreen'},
                 plot_kws={'alpha': 0.6, 's': 20},
                 diag_kws={'alpha': 0.7, 'linewidth': 2})
g.fig.suptitle('Pair Plot: Top 5 Most Discriminative Ratios',
               y=1.02, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/pairplot_best_predictors.png', dpi=300, bbox_inches='tight')
plt.show()


################################################################################
# check correlation among all ratios
all_corr = df[sep_df['Ratio']].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(all_corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5)
plt.title('Correlation Among all Ratios')
plt.tight_layout
# plt.savefig('../outputs/Correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# removing entries with a correlation of >= 0.8

sep_df_focus = sep_df[~sep_df['Ratio'].str.contains('Net Profit Margin', case=False, na=False) &
                      ~sep_df['Ratio'].str.contains('ROA', case=False, na=False) &
                      ~sep_df['Ratio'].str.contains('Operating Margin', case=False, na=False) &
                      ~sep_df['Ratio'].str.contains('EbitDA Margin', case=False, na=False) &
                      ~sep_df['Ratio'].str.contains('EBIT Margin', case=False, na=False)]

all_corr_focus = df[sep_df_focus['Ratio']].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(all_corr_focus, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5)
plt.title('Correlation Among all Ratios')
plt.tight_layout
plt.savefig('../outputs/Correlation_matrix_focus.png', dpi=300, bbox_inches='tight')
plt.show()

"""
## Feature Selection Process

**Initial Feature Selection (Hypothesis-Driven):**
We initially selected five ratios based on credit risk theory:
- Current Ratio (liquidity)
- Debt/Equity (leverage)
- Net Profit Margin (profitability)
- ROA (efficiency)
- Free Cash Flow (cash generation)

**Systematic Testing (Data-Driven):**
However, comprehensive testing of all 16 financial ratios revealed:
1. Pre-Tax Profit Margin (d=1.238) - strongest predictor
2. Long-term Debt/Capital (d=1.099) - better than Debt/Equity
3. Several margin ratios outperformed our initial selection

**Key Insight:**
This demonstrates that data-driven feature selection can uncover 
relationships not obvious from domain knowledge alone. In this dataset,
profitability margins are far more predictive than traditional 
leverage or cash flow metrics.

**Final Selection:**
We combined statistical evidence (effect sizes) with domain expertise
(avoiding multicollinearity, ensuring interpretability) to select:
'Pre-Tax Profit Margin', 'Long-term Debt / Capital', 'ROI - Return On Investment',
 'Current Ratio', 'Gross Margin'
"""

################################################################################
# The top 5 features are selected
# Here is just a recap focused on them

final_features = [
    'Pre-Tax Profit Margin',       # Profitability (d=1.238) - strongest predictor
    'Long-term Debt / Capital',    # Leverage (d=1.099) - debt structure  
    'ROI - Return On Investment',  # Returns (d=0.973) - investment efficiency
    'Current Ratio',               # Liquidity (d=0.810) - short-term safety
    'Gross Margin',                # Operating efficiency (d=0.459)
]

print("\n" + "="*70)
print("FINAL FEATURE SET - Option 1 (5 Features)")
print("="*70)

results_df = pd.DataFrame(separation_scores)

for i, feat in enumerate(final_features, 1):
    row = results_df[results_df['Ratio'] == feat].iloc[0]
    # row = separation_scores_df[separation_scores_df['Ratio'] == feat].iloc[0]
    print(f"\n{i}. {feat}")
    print(f"   Effect size (Cohen's d): {row['Cohens_d']:.3f}")
    print(f"   p-value: {row['p_value']:.2e}")
    # print(f"   Mean(Non-IG): {row['Mean_Non_IG']:8.2f}")
    # print(f"   Mean(IG):     {row['Mean_IG']:8.2f}")

# Check correlations in final set
print("\n=== Correlation Matrix: Final 5 Features ===")
final_corr = df[final_features].corr()
print(final_corr.round(3))

# Visualize
plt.figure(figsize=(10, 8))
sns.heatmap(final_corr, annot=True, fmt='.3f', cmap='coolwarm',
            center=0, square=True, linewidths=2, vmin=-1, vmax=1,
            cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix: Final Feature Set', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/final_features_correlation.png', dpi=300, bbox_inches='tight')
plt.show()

################################################################################
# Verify with VIF (Variance Inflation Factor)

from statsmodels.stats.outliers_influence import variance_inflation_factor

# Prepare data
X = df[final_features].dropna()

# Calculate VIF for each feature
vif_data = pd.DataFrame()
vif_data["Feature"] = final_features
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(final_features))]

print("\n=== Variance Inflation Factors (VIF) ===")
print(vif_data.to_string(index=False))
print("\nInterpretation:")
print("  VIF < 5:    No multicollinearity concern")
print("  VIF 5-10:   Moderate multicollinearity")  
print("  VIF > 10:   Severe multicollinearity - remove feature")

# all VIF are below 2.3 -> all good!

print("\n" + "="*80)
print("Final Feature Set - Summary Table")
print("="*80)

summary_data = []
for feat in final_features:
    row = results_df[results_df['Ratio'] == feat].iloc[0]
    summary_data.append({
        'Feature': feat,
        'Effect_Size': f"{row['Cohens_d']:.3f}",
        'p_value': f"{row['p_value']:.2e}"
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))


################################################################################
print("\n" + "="*80)
print("BUSINESS INTERPRETATION OF FINAL FEATURES")
print("="*80)

interpretations = {
    'Pre-Tax Profit Margin': """
    Measures profitability before tax obligations. IG companies show significantly
    higher pre-tax margins (mean difference: 13.12%), indicating stronger core
    business profitability and ability to service debt.
    """,
    
    'Long-term Debt / Capital': """
    Captures long-term capital structure. Lower values indicate less reliance on
    debt financing, reducing financial risk. This metric is more stable than
    Debt/Equity and handles negative equity situations.
    """,
    
    'ROI - Return On Investment': """
    Measures efficiency of capital deployment. Higher ROI indicates the company
    generates strong returns on invested capital, suggesting quality management
    and competitive positioning.
    """,
    
    'Current Ratio': """
    Traditional liquidity measure (Current Assets / Current Liabilities).
    Interestingly, IG companies show slightly lower ratios, possibly indicating
    more efficient working capital management rather than precautionary hoarding.
    """,
    
    'Gross Margin': """
    Measures pricing power and cost efficiency at the operational level.
    Higher gross margins provide buffer for operating expenses and debt service,
    indicating stronger business fundamentals.
    """
}

for feat in final_features:
    print(f"\n{feat}:")
    print(interpretations[feat].strip())

################################################################################

limitations = """
1. TEMPORAL LIMITATIONS
   - Cross-sectional snapshot (no time series)
   - Cannot model rating transitions or upgrades/downgrades
   - No visibility into business cycle effects
   - Single observation per company

2. DATA COMPLETENESS & QUALITY
   - Public companies only (bias toward larger, more established firms)
   - Kaggle dataset - unknown data collection methodology
   - Potential survivorship bias (failed companies may be underrepresented)
   - Some ratios show anomalies (e.g., negative Debt/Equity values)
   - Missing values in some financial ratios

3. MISSING CRITICAL BANKING DATA
   In a real corporate credit portfolio, banks would have:
   - Relationship history and payment behavior
   - Collateral and guarantee information
   - Loan covenants and conditions
   - Industry-specific risk factors
   - Management quality assessments
   - Forward-looking guidance and projections
   - Qualitative factors (governance, strategy, market position)

4. REPRESENTATIVENESS CONCERNS
   - Unknown if this sample represents target lending population
   - May not capture full range of credit quality (especially distressed firms)
   - Rating agency ratings may differ from internal bank ratings
   - No information on loan characteristics (size, maturity, seniority)

5. FEATURE LIMITATIONS
   - Only financial statement ratios available
   - No market-based indicators (stock volatility, CDS spreads)
   - No macroeconomic variables (GDP growth, interest rates, sector trends)
   - Cannot model contagion or systemic risk

6. MODEL LIMITATIONS
   - Binary IG/non-IG oversimplifies 20+ rating grades
   - Loss Given Default (LGD) not considered
   - Expected Loss = PD x LGD x EAD not calculable
   - No calibration to actual default rates
"""