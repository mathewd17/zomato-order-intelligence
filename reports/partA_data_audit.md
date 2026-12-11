# Data Quality Assessment

| Dimension | Defect identified | Affected records | Cleaning action / Result |
|---|---|---:|---|
| Accuracy | Exact duplicate rows | 400 | Removed using `drop_duplicates()` |
| Accuracy | Impossible records (zero items or negative distance) | 40 | Removed |
| Accuracy | Invalid distances in cleaned data | 0 | No invalid distances remained |
| Accuracy | Invalid item counts in cleaned data | 0 | No invalid item counts remained |
| Completeness | Missing distance values | 479 | Imputed using training median |
| Completeness | Missing preparation time values | 360 | Imputed using training median |
| Completeness | Missing rider load values | 359 | Imputed using training median |
| Completeness | Missing weather values | 239 | Imputed using training mode |
| Consistency | Bangalore and inconsistent city formatting | 76 Bangalore records, plus casing/whitespace variants | Standardized city names |
| Consistency | Weather values represented as text "NA" | 240 after duplicate removal | Converted to actual missing values |
| Timeliness | Orders outside expected date range | 0 | No timeliness defects found |

**Overall assessment:** The raw dataset contained duplicate records, inconsistent categorical values, missing values and impossible records. These were addressed through cleaning, standardization, validation and train-based imputation. The final cleaned dataset contains 11,960 records. The cleaned dataset retains missing values for the required train/test preprocessing workflow; the imputed datasets have no missing values in the four specified columns.

## Hypothesis Test 1: Weather vs Delivery Time

**Objective:** Determine whether delivery-time distributions differ between clear and rainy weather.

**Hypotheses:**
- H₀: Delivery-time distributions are the same for clear and rainy weather.
- H₁: Delivery-time distributions differ between clear and rainy weather.

**Normality assessment:** Shapiro-Wilk tests were performed on reproducible samples of 500 observations from each group.

- Clear weather: p-value < 0.05
- Rain: p-value < 0.05

Both groups showed evidence against normality.

**Statistical test:** Mann-Whitney U test (two-sided).

| Metric | Result |
|---|---:|
| U statistic | 5,216,525 |
| P-value | Approximately 0 |
| Significance level | 0.05 |
| Decision | Reject H₀ |

**Conclusion:** There is statistically significant evidence that delivery-time distributions differ between clear and rainy weather. This result indicates an association and does not establish causation.

**Type I and Type II Errors:**

| Error | Meaning in this project |
|---|---|
| Type I Error (False Positive) | Concluding that clear and rainy weather have different delivery-time distributions when, in reality, no difference exists. |
| Type II Error (False Negative) | Failing to detect a difference between clear and rainy weather when a real difference exists. |

## Hypothesis Test 2: City vs Delivery Time

**Objective:** Determine whether delivery-time distributions differ across the five cities.

**Hypotheses:**
- H₀: Delivery-time distributions are the same across all five cities.
- H₁: At least one city has a different delivery-time distribution.

**Normality assessment:** Shapiro-Wilk tests were performed on reproducible samples of 500 observations per city. All five cities had p-values below 0.05, indicating evidence against normality.

**Statistical test:** Kruskal-Wallis test.

| Metric | Result |
|---|---:|
| H statistic | 2.99 |
| P-value | 0.558898 |
| Significance level | 0.05 |
| Decision | Fail to reject H₀ |

**Conclusion:** There is insufficient statistical evidence to conclude that delivery-time distributions differ across the five cities.

## Hypothesis Test 3: Payment Mode vs Cancellation

**Objective:** Determine whether payment mode and order cancellation are statistically associated.

**Hypotheses:**
- H₀: Payment mode and cancellation are independent.
- H₁: Payment mode and cancellation are associated.

**Statistical test:** Chi-square test of independence.

**Observed frequencies:**

| Payment mode | Not cancelled | Cancelled |
|---|---:|---:|
| Card | 1841 | 96 |
| COD | 1574 | 247 |
| UPI | 4653 | 245 |
| Wallet | 874 | 38 |

**Expected frequencies:**

| Payment mode | Not cancelled | Cancelled |
|---|---:|---:|
| Card | 1810.27 | 126.73 |
| COD | 1701.86 | 119.14 |
| UPI | 4577.54 | 320.46 |
| Wallet | 852.33 | 59.67 |

| Metric | Result |
|---|---:|
| Chi-square statistic | 182.2249 |
| Degrees of freedom | 3 |
| P-value | < 0.000001 |
| Significance level | 0.05 |
| Decision | Reject H₀ |

**Conclusion:** Payment mode is significantly associated with order cancellation. COD orders have a higher observed cancellation rate than the other payment modes. However, this association does not establish that payment mode causes cancellations, as other factors may influence the relationship.

## Hypothesis Test 4: 95% Confidence Interval

**Objective:** Estimate the population mean delivery time using the imputed training dataset.

| Metric | Result |
|---|---:|
| Sample mean | 53.92 minutes |
| Lower confidence limit | 53.62 minutes |
| Upper confidence limit | 54.21 minutes |
| Confidence level | 95% |

**Conclusion:** We are 95% confident that the population mean delivery time lies between 53.62 and 54.21 minutes. If repeated samples were taken and intervals constructed using this method, approximately 95% of those intervals would contain the true population mean.