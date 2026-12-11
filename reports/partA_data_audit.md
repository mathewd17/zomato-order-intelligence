## Cleaning-Step Audit Log

The following table records the row count and total missing cells across `distance_km`, `prep_time_min`, `rider_load` and `weather` after each cleaning step.

| Stage | Rows remaining | Missing cells |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| After cleaning step 1: Remove exact duplicates | 12,000 | 1,200 |
| After cleaning step 2: Standardize strings and replace weather "NA" | 12,000 | 1,440 |
| After cleaning step 3: Correct data types | 12,000 | 1,440 |
| After cleaning step 4: Remove impossible records | 11,960 | 1,437 |
| After outlier flagging (training) | 9,568 | 1,148 |
| After outlier flagging (testing) | 2,392 | 289 |
| After imputation (training) | 9,568 | 0 |
| After imputation (testing) | 2,392 | 0 |

**Outlier flagging:** Training data contained 124 outliers and testing data contained 30 outliers. The IQR boundaries were -589 and 2,059, calculated using training data only. Flagged rows were retained.

**Imputation:** Training medians and weather mode were applied to both datasets. The resulting imputed datasets contained zero missing values in the four specified columns.

# Data Quality Assessment

| Dimension | Defect identified | Affected records | Cleaning action / Result |
|---|---|---|---|
| Accuracy | Exact duplicates and impossible records (zero items or negative distance) | 400 duplicate rows; 40 impossible rows | Removed in cleaning steps 1 and 4 |
| Completeness | Missing distance, preparation time, rider load and weather values; text "NA" values | 479 distance, 360 preparation time, 359 rider load and 239 weather missing values after cleaning; 240 text "NA" values converted | Replaced text "NA" with missing values in step 2; imputed using training statistics in task 4 |
| Consistency | Bangalore spelling and inconsistent city formatting, two timestamp formats, order values stored as text | 76 Bangalore records plus casing/whitespace variants; two timestamp formats; order-value conversion applied | Standardized strings in step 2 and corrected types in step 3 |
| Timeliness | Orders outside expected date range or in the future | 0 | No timeliness defects found |

**Overall assessment:** The raw dataset contained duplicate records, inconsistent categorical values, missing values and impossible records. These were addressed through cleaning, standardization, validation and train-based imputation. The final cleaned dataset contains 11,960 records. The cleaned dataset retains missing values for the required train/test preprocessing workflow; the imputed datasets have no missing values in the four specified columns.

## Exploratory Data Analysis

### Skewness Analysis

Skewness measures the asymmetry of a data distribution. A positive value indicates right skew, while a negative value indicates left skew.

Log transformation using `np.log1p()` was applied to examine its effect on skewness.

| Feature | Original Skewness | After Log Transformation |
|---|---:|---:|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

**Observation:** Log transformation significantly reduced the positive skewness of both features, particularly `order_value_inr`.

### Correlation Analysis

The three features with the highest absolute correlation with `delivery_time_min` are:

| Feature | Correlation Coefficient |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

**Observation:** `distance_km` has the strongest positive correlation with delivery time, followed by `prep_time_min` and `avg_prep_min`.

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
| P-value | < 0.000001 |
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