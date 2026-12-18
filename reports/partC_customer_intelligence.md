# Customer Intelligence: Segmentation, Anomaly Detection and Recommendation

## 1. Customer Segmentation

### 1.1 Feature Selection and Standardisation

Four behavioural features were selected from `customers.csv`:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

No missing values were found in the selected features.

The features have different numerical scales. StandardScaler was therefore used to standardise them before applying KMeans clustering. This prevents features with larger numerical values from dominating the distance calculations.

### 1.2 KMeans Model Selection

KMeans models were evaluated for K=2 through K=7 using:

- `n_init=10`
- `random_state=42`

WCSS and Dunn Index were calculated for each configuration.

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.0425 | 0.174048 |
| 3 | 900.6426 | 0.334182 |
| 4 | 811.7905 | 0.010842 |
| 5 | 741.7513 | 0.013770 |
| 6 | 702.1487 | 0.028165 |
| 7 | 667.2131 | 0.028165 |

**Selected K: 3**

The WCSS decreases substantially when moving from K=2 to K=3, indicating a significant improvement in cluster compactness. The Dunn Index is also highest at K=3, indicating the best separation relative to within-cluster distances among the evaluated configurations.

Both metrics support selecting three customer segments.

### 1.3 Segment Sizes and Profiles

The selected KMeans model produced the following segment sizes:

| Cluster | Number of Customers |
|---|---:|
| 0 | 338 |
| 1 | 842 |
| 2 | 620 |
| **Total** | **1,800** |

The following table shows the mean values of the original, unscaled behavioural features.

| Cluster | Monthly Orders | Average Order Value (INR) | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|
| 0 | 5.08 | 647.27 | 0.15 | 0.40 |
| 1 | 3.06 | 280.62 | 0.10 | 0.05 |
| 2 | 9.01 | 421.31 | 0.45 | 0.10 |

#### Cluster 0 — High-Value, Late-Night Customers

This segment contains 338 customers. They have the highest average order value (₹647.27) and the highest late-night share (0.40).

**Business action:** Promote premium restaurants and targeted late-night offers to encourage higher-value orders during late-night hours.

#### Cluster 1 — Low-Frequency, Low-Value Customers

This is the largest segment, containing 842 customers. They have the lowest monthly order frequency (3.06) and average order value (₹280.62).

**Business action:** Encourage repeat purchases through personalised restaurant discovery and incentives for subsequent orders.

#### Cluster 2 — Frequent, Promotion-Responsive Customers

This segment contains 620 customers and has the highest monthly order frequency (9.01) and promo share (0.45).

**Business action:** Introduce targeted loyalty rewards and bundled promotional offers to retain frequent customers while encouraging continued engagement.

### 1.4 PCA Analysis

Principal Component Analysis (PCA) was applied to the four standardised behavioural features.

The explained variance ratio was:

| Component | Explained Variance |
|---|---:|
| PC1 | 53.41% |
| PC2 | 40.46% |
| PC3 | 3.37% |
| PC4 | 2.76% |

Cumulative explained variance:

| Components | Cumulative Explained Variance |
|---:|---:|
| 1 | 53.41% |
| 2 | 93.87% |
| 3 | 97.24% |
| 4 | 100.00% |

Three principal components are required to retain at least 95% of the total variance.

The first two components explain 93.87% of the variance, making them suitable for a two-dimensional visualisation of the customer segments.

#### 2D PCA Cluster Centroids

| Cluster | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

**PCA limitations:**

The two-dimensional PCA representation retains 93.87% of the variance, meaning some information from the original four features is lost. PCA also creates new combinations of the original features, which can make the resulting components less directly interpretable from a business perspective.

---

## 2. Anomaly Detection

### 2.1 Detection Methods

Anomaly detection was performed on the cleaned orders dataset using the combined training and test data.

The following approaches were evaluated:

1. **Z-score:** Orders with an absolute Z-score greater than 3 for `order_value_inr` were flagged.
2. **IQR:** The Interquartile Range rule was applied to `order_value_inr`.
3. **Isolation Forest:** Used the following features:
   - `items`
   - `order_value_inr`
   - `distance_km`
   - `prep_time_min`
   - `rider_load`

Numeric missing values were median-imputed before applying the anomaly detection methods.

Isolation Forest was initially evaluated with a contamination setting of 0.01 and random state 42.

### 2.2 Anomaly Detection Evaluation

Each method was evaluated against `anomaly_truth.csv`.

The following metrics were used:

- **Flagged:** Total number of records identified as anomalies.
- **True Positives:** Actual anomalies correctly identified.
- **Precision:** Proportion of flagged records that were actual anomalies.
- **Recall:** Proportion of actual anomalies successfully identified.
- **F1:** Harmonic mean of precision and recall.

| Method | Flagged | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

**Observations:**

- Z-score identified all 120 actual anomalies without producing false positives.
- IQR also identified all actual anomalies but generated 36 false positives.
- Isolation Forest identified 117 of the 120 actual anomalies, with only 3 false positives.

Z-score achieved the highest F1-score on this dataset. However, Isolation Forest also demonstrated strong performance and provides a multivariate approach by considering five order-related features rather than only order value.

### 2.3 Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated with three contamination settings.

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.6667 |
| 0.010 | 120 | 117 | 0.975 | 0.975 | 0.9750 |
| 0.020 | 240 | 120 | 0.500 | 1.000 | 0.6667 |

A contamination setting of 0.01 provided the best balance, achieving an F1-score of 0.975, with 97.5% precision and recall.

At 0.005, the model missed half of the actual anomalies. At 0.02, it detected all actual anomalies but generated many false positives.

### 2.4 Deployment Recommendation

Isolation Forest with contamination 0.01 is the preferred deployment method based on these results. The original `order_value_inr` distribution had a skewness of 10.5778, indicating extreme positive skew. Such skewness can distort the mean and standard deviation, making Z-score detection less reliable, particularly when extreme values mask other anomalies. Isolation Forest achieved a strong balance between precision and recall in the sensitivity analysis.

---

## 3. Item-Based Collaborative Filtering

### 3.1 Dataset Overview

The recommendation system used `interactions.csv`, containing user-restaurant ratings.

| Metric | Value |
|---|---:|
| Total interactions | 19,694 |
| Unique users | 2,996 |
| Unique restaurants | 80 |
| Missing values | 0 |
| Matrix sparsity | 91.78% |

The user-restaurant interaction matrix is highly sparse, with only 8.22% of possible user-restaurant combinations containing ratings.

### 3.2 Train-Test Split

Interactions were randomly split into training and testing sets using `random_state=42`.

| Dataset | Interactions |
|---|---:|
| Training | 15,755 |
| Testing | 3,939 |

The model's user means and item similarities were calculated using training interactions only to prevent information leakage from the test set.

### 3.3 User Mean-Centred Ratings

A user-restaurant matrix was constructed using training interactions.

Each user's average training rating was calculated, and individual ratings were mean-centred by subtracting the corresponding user mean.

Missing ratings were treated as zero only during similarity calculation, representing the absence of a recorded preference deviation.

### 3.4 Item-Item Similarity

Cosine similarity was calculated between restaurant columns using the mean-centred rating matrix.

The resulting item-item similarity matrix had dimensions of 80 × 80.

Positive similarities indicate restaurants with similar user preference patterns, while negative similarities indicate opposing patterns.

### 3.5 Rating Prediction

Predicted ratings were calculated using the user's mean rating and similarity-weighted deviations from that mean.

The prediction method followed these rules:

- Only restaurants rated by the user in the training set were considered as neighbours.
- Only positive similarities were retained.
- A maximum of 10 neighbours was selected.
- Similarity ties were resolved using the smaller restaurant ID.
- The similarity-weighted rating adjustment was added to the user's mean.
- If no positive neighbours were available, the user's mean was used.
- If a user had no training ratings, the global training mean was used.

### 3.6 Model Evaluation

The item-based collaborative filtering model was evaluated against a global mean baseline using test RMSE.

| Model | Test RMSE |
|---|---:|
| Global Mean Baseline | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

The item-based collaborative filtering model achieved a lower RMSE than the global mean baseline, demonstrating improved rating prediction through the use of user preferences and restaurant similarities.

The RMSE reduction relative to the baseline was approximately 14.44%.

### 3.7 Final Top-5 Restaurant Recommendations

After evaluation, the recommendation model was refitted using all available interactions.

User means and item-item similarities were recalculated using the complete interaction dataset. Restaurants already rated by each user were excluded from recommendations.

The following top-five recommendations were generated:

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

All three recommendation lists matched the expected restaurant IDs and ranking order specified in the project brief.

---

## 4. Conclusion

Part C implemented three customer intelligence capabilities:

1. **Customer segmentation:** KMeans identified three distinct behavioural customer segments, each with a corresponding business action.
2. **Anomaly detection:** Isolation Forest with contamination 0.01 achieved an F1-score of 0.975 and provided the strongest balance between precision and recall in the sensitivity analysis.
3. **Restaurant recommendation:** Item-based collaborative filtering achieved a test RMSE of 1.0055, outperforming the global mean baseline of 1.1751.

Together, these capabilities provide insights into customer behaviour, identify unusual order patterns, and support personalised restaurant recommendations.