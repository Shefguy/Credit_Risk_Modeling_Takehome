# Corporate Credit Risk Modeling: Investment Grade Classification

**Senior Risk Model Developer Assignment**

---

## Executive Summary

This report presents credit risk models for corporate Investment Grade classification using financial ratios. Two models were developed: logistic regression (AUC=0.798) and gradient boosting (AUC=0.900). The gradient boosting model is recommended as champion, with logistic regression as challenger. A threshold-based allocation framework demonstrates practical application, distributing €100M across approved companies.

**Key Results:**
- Champion: Gradient Boosting (AUC=0.900, Accuracy=83.9%)
- Challenger: Logistic Regression (AUC=0.798, Accuracy=75.1%)
- Credit Allocation: 71% approval, 84.6% precision, +19.3pp IG rate improvement

---

## 1. Problem Definition & Data Understanding

### 1.1 Business Context

**Objective:** Develop internal models to support corporate credit decisions (approval/rejection, limit setting, pricing).

**Target Variable:** Binary classification
- Investment Grade (IG=1): AAA through BBB- (lower risk)
- Sub-Investment Grade (IG=0): BB+ through D (higher risk)

### 1.2 Dataset

**Source:** Kaggle "Corporate Credit Rating with Financial Ratios"
- Total: 7805 companies
- Split: 70/30 train/test, stratified
- Class balance: 65% IG, 35% Non-IG

### 1.3 Feature Selection

**Methodology:** Effect size analysis (Cohen's d), correlation screening, VIF validation

**Final 5 Features:**
1. **Pre-Tax Profit Margin** (d=1.238) - Profitability
2. **Long-term Debt/Capital** (d=1.099) - Leverage
3. **ROI** (d=0.973) - Returns
4. **Current Ratio** (d=0.810) - Liquidity
5. **Gross Margin** (d=0.459) - Operating efficiency

**Rationale:** All VIF<2.3 (low multicollinearity), covers diverse risk dimensions, strong discriminative power.

### 1.4 Key EDA Findings

- All ratios statistically significant (p<0.001) but varying effect sizes
- Profitability and leverage strongest predictors
- **Counterintuitive:** Lower current ratio → higher IG probability (efficient working capital management)
- High correlation among margin ratios (removed redundancy)

### 1.5 Dataset Limitations

- Cross-sectional (no time dimension)
- Public companies only (large firm bias)
- Missing: management quality, collateral, relationship history, forward guidance
- Cannot calculate Expected Loss (no LGD/EAD data)
- Ratings from agencies (may differ from internal assessments)

---

## 2. Classical Statistical Model: Logistic Regression

### 2.1 Model Results

**Performance:**
- Test AUC: **0.798** (good discrimination)
- Test Accuracy: **75.1%**
- Pseudo R²: 0.145
- Excellent generalization (test ≥ train)

**Top Coefficients (standardized):**
- ROI: +2.13 (OR=8.41) - Strongest positive
- Long-term Debt/Capital: -2.27 (OR=0.10) - Strongest negative
- Current Ratio: -0.46 (OR=0.63) - Inverse relationship
- Pre-Tax Margin: -0.03 (negligible in multivariate context)

### 2.2 Diagnostics

**Strengths:**
✓ Well-calibrated probabilities
✓ Highly interpretable (odds ratios)
✓ Fast, simple deployment
✓ No multicollinearity (VIF<2.3)

**Weaknesses:**
⚠ Non uniform residual pattern (systematic bias at extremes)
⚠ Linear assumption limiting
⚠ Cannot capture interactions

**Conclusion:** Solid baseline with good interpretability but systematic residual bias suggests non-linear methods may improve.

---

## 3. Machine Learning Model: Gradient Boosting

### 3.1 Algorithm & Configuration

**Algorithm:** Gradient Boosting Classifier
- 100 trees, max_depth=3, learning_rate=0.1
- Early stopping, stochastic sampling (subsample=0.8)
- 5-fold cross-validation (stable performance)

**Justification:** Captures non-linearities, interaction effects, robust to outliers, proven in credit scoring.

### 3.2 Performance Results

| Metric | Logistic | GB | Improvement |
|--------|----------|----|----|
| **Test AUC** | 0.798 | **0.900** | **+12.8%** |
| **Accuracy** | 75.1% | **83.9%** | **+8.8pp** |
| **Avg Precision** | 0.845 | **0.934** | **+10.5%** |
| **Brier Score** | 0.173 | **0.117** | **-32.4%** |

**No overfitting:** Train-test gap only 0.017 AUC

### 3.3 SHAP Analysis

**Global Importance (SHAP):**
1. Long-term Debt/Capital - Most influential (negative relationship)
2. Pre-Tax Profit Margin - Strong positive
3. ROI - Strong positive
4. Current Ratio - Inverse relationship (efficiency signal)
5. Gross Margin - Weakest

**Local Example - High Confidence IG (P=0.97):**
- Strong profitability (+0.68 Pre-Tax, +0.65 ROI)
- Moderate leverage acceptable (+0.14)
- Low current ratio seen as efficiency (+0.61)

**Business Value:** SHAP waterfall plots explain individual predictions to credit officers, clients, regulators.

### 3.4 Residual Analysis

**Non uniform pattern persists** despite non-linearity capability.

**Interpretation:** Pattern appears in both models → **data limitation** not model failure. Missing predictors (management quality, industry dynamics, macro factors) needed for perfect calibration.

---

## 4. Model Comparison & Recommendation

### 4.1 Comparison Summary

**Predictive Performance: GB Wins**
- Superior discrimination (AUC: 0.900 vs 0.798)
- Better calibration (Brier: 0.117 vs 0.173)
- Higher accuracy (83.9% vs 75.1%)

**Interpretability: Logistic Wins**
- Direct coefficient interpretation
- Simple formula vs. 100 trees
- But: SHAP provides adequate GB interpretability

**Implementation: Logistic Simpler**
- Faster training (<1s vs 30s)
- Easier deployment (single equation)
- Lower maintenance complexity

**Robustness: Tie**
- Both generalize well (minimal overfitting)
- Both show same residual pattern (data issue)
- GB has validated stability (5-fold CV)

### 4.2 Final Recommendation

**CHAMPION MODEL: Gradient Boosting**

**Justification:**
1. Substantial performance improvement (AUC +0.10)
2. Better probability calibration (-32% Brier)
3. Captures non-linear patterns
4. SHAP provides interpretability
5. Industry-standard complexity justified by performance

**CHALLENGER MODEL: Logistic Regression**

**Role:** Validation benchmark, regulatory reporting, interpretability baseline

### 4.3 Deployment Strategy

**Dual-Model Approach:**

**Primary (GB):** 
- Credit scoring and decisioning
- Limit allocation
- Portfolio monitoring

**Secondary (Logistic):**
- Model validation
- Regulatory compliance
- Override analysis

**Workflow Integration:**
1. GB model scores application → IG probability
2. SHAP explanation generated
3. Credit analyst reviews with financial statements
4. Relationship manager adds context
5. Portfolio management checks concentration limits
6. Credit committee final decision

**Model Monitoring:**
- Quarterly: Performance tracking, population drift
- Annual: Full revalidation, recalibration
- Ongoing: Override analysis, false positive/negative review

---

## 5. Credit Limit Allocation

### 5.1 Methodology

**Approach:** Binary threshold with risk-adjusted allocation

**Logic:**
1. Set IG probability threshold (0.5)
2. Companies below threshold: **Rejected** (no credit)
3. Companies above threshold: **Approved** with limits proportional to IG probability
4. Apply min (€10k) and max (€500k) caps
5. Scale to total €100M budget

### 5.2 Results

**Portfolio Composition:**
- Approved: 1,665 companies (71%)
- Rejected: 677 companies (29%)
- Total allocated: €100,000,000
- Average limit: €60,060
- Range: €36,263 - €70,119

**Decision Quality:**
- **Precision: 84.6%** - Of approved, 85% are actually IG
- **Recall: 92.1%** - Captured 92% of all IG companies
- **Portfolio IG rate: 84.6%** vs 65.3% baseline (+19.3pp)
- Type I errors (reject good): 121 companies
- Type II errors (approve bad): 256 companies

**Interpretation:** Model successfully concentrates capital on higher-quality borrowers while capturing most creditworthy opportunities.

### 5.3 Additional Data Required (Real Banking)

**Critical Missing Information:**
- Company size (revenue, assets) - sizing limits
- Loan structure (collateral, seniority, covenants)
- Existing exposures and relationship profitability
- Concentration limits (industry, geography, single-name)
- Loss Given Default estimates (for Expected Loss)
- Regulatory capital requirements
- Management quality and strategy assessment

**Integration Needs:**
- Credit bureau data
- Payment history
- Market data (CDS, bond yields)
- Stress testing scenarios
- Economic capital allocation

---

## 6. Conclusion

This analysis demonstrates a rigorous approach to corporate credit risk modeling:

1. **Systematic feature selection** based on effect sizes and multicollinearity analysis identified 5 optimal predictors covering diverse risk dimensions.

2. **Gradient boosting substantially outperforms logistic regression** (AUC 0.900 vs 0.798), capturing non-linear relationships while maintaining interpretability through SHAP analysis.

3. **Persistent residual patterns in both models** indicate fundamental data limitations - additional qualitative and forward-looking predictors needed for perfect calibration.

4. **Practical credit allocation framework** demonstrates model integration into banking workflow, achieving 84.6% portfolio precision with 92.1% recall.

5. **Dual-model deployment strategy** balances performance (GB champion) with simplicity (Logistic challenger), supporting both decisioning and regulatory needs.

**Next Steps:**
- Parallel testing in shadow mode (3 months)
- Staff training on SHAP interpretation
- Integration with additional internal data sources
- Quarterly performance monitoring framework
- Annual recalibration with new vintages

The gradient boosting model is production-ready and recommended for deployment as the primary credit scoring tool, with logistic regression maintained as a validation benchmark.

---

**Appendix: Key Visualizations**

**Shap Summary**
![Shap_summary_plot](outputs/shap_summary_plot.png)

**Credit Limit Analysis**
![Credit_alloction](outputs/credit_limit_threshold_analysis.png)

**Residuals**
Logit Residuals
![Residual_diagnostics_logit](outputs/residual_check.png)
GB Residuals
![Residual_diagnostics_GB](outputs/gb_residuals.png)