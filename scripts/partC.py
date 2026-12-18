import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances, precision_score, recall_score, f1_score, mean_squared_error
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from scipy.stats import zscore
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity



# Load customer data
customers = pd.read_csv("data/customers.csv")

# Select the four behavioural features
features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[features]

# Check the dataset
print("Dataset shape:", X.shape)
print("\nMissing values:")
print(X.isnull().sum())
print("\nFeature summary:")
print(X.describe())

# Standardise the four behavioural features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compute pairwise distances between all customers
dists = pairwise_distances(X_scaled)

# Store clustering results
clustering_results = []

# Run K-Means for K values from 2 to 7
for k in range(2, 8):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    # Calculate Within-Cluster Sum of Squares
    wcss = kmeans.inertia_

    # Identify pairs belonging to the same cluster
    same_cluster = labels[:, None] == labels[None, :]

    # Calculate maximum intra-cluster and minimum inter-cluster distances
    max_intra = dists[same_cluster].max()
    min_inter = dists[~same_cluster].min()

    # Calculate Dunn Index
    dunn_index = min_inter / max_intra

    clustering_results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn Index": dunn_index
    })

# Display results
results_df = pd.DataFrame(clustering_results)

print("\nClustering Results:")
print(results_df.to_string(index=False))


# Fit the final KMeans model with K=3
final_kmeans = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=42
)

# Assign each customer to a cluster
customers["cluster"] = final_kmeans.fit_predict(X_scaled)

# Calculate the number of customers in each cluster
segment_sizes = customers["cluster"].value_counts().sort_index()

# Calculate the mean of the original, unscaled features
segment_profiles = customers.groupby("cluster")[features].mean()

# Display segment sizes and profiles
print("\nSegment Sizes:")
print(segment_sizes)

print("\nSegment Profiles:")
print(segment_profiles.round(2))


# Fit PCA on the four standardised features
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Display explained variance ratio for each component
print("\nExplained Variance Ratio:")
for i, variance in enumerate(pca.explained_variance_ratio_, start=1):
    print(f"PC{i}: {variance:.4f} ({variance * 100:.2f}%)")

# Calculate cumulative explained variance
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

print("\nCumulative Explained Variance:")
for i, variance in enumerate(cumulative_variance, start=1):
    print(f"First {i} component(s): {variance:.4f}")

# Find the number of components needed to explain 95% variance
components_95 = np.argmax(cumulative_variance >= 0.95) + 1

print(f"\nComponents needed for 95% variance: {components_95}")

# Calculate 2D PCA coordinates
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

# Calculate PCA centroid coordinates for each cluster
pca_centroids = pd.DataFrame({
    "PC1": X_pca_2d[:, 0],
    "PC2": X_pca_2d[:, 1],
    "cluster": customers["cluster"]
}).groupby("cluster")[["PC1", "PC2"]].mean()

print("\n2D PCA Cluster Centroids:")
print(pca_centroids.round(4))



# Load cleaned training and test datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Combine both datasets for anomaly detection
orders = pd.concat([train, test], ignore_index=True)

print(f"\nCombined Orders Shape: {orders.shape}")
print("\nMissing Values:")
print(orders.isnull().sum())



# Features used for anomaly detection
anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

# Create a copy of original combined dataset 
orders_imputed = orders.copy()

# Replace missing values with the median 
imputer = SimpleImputer(strategy="median")
orders_imputed[anomaly_features] = imputer.fit_transform(
    orders_imputed[anomaly_features]
)

# Missing values check
print("\nMissing values after imputation:")
print(orders_imputed[anomaly_features].isnull().sum())



# Calculate Z-scores for order values
orders_imputed["z_score"] = zscore(orders_imputed["order_value_inr"])

# Flag orders whose absolute Z-score exceeds 3
orders_imputed["zscore_anomaly"] = (
    orders_imputed["z_score"].abs() > 3
)

# Count flagged anomalies
print("\nZ-score Anomaly Count:",
      orders_imputed["zscore_anomaly"].sum())


# Calculate the first and third quartiles
Q1 = orders_imputed["order_value_inr"].quantile(0.25)
Q3 = orders_imputed["order_value_inr"].quantile(0.75)

# Calculate the Interquartile Range
IQR = Q3 - Q1

# Calculate lower and upper anomaly boundaries
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Flag orders outside these boundaries
orders_imputed["iqr_anomaly"] = (
    (orders_imputed["order_value_inr"] < lower_bound) |
    (orders_imputed["order_value_inr"] > upper_bound)
)

# Display results
print(f"\nQ1: {Q1}")
print(f"Q3: {Q3}")
print(f"IQR: {IQR}")
print(f"Lower Bound: {lower_bound}")
print(f"Upper Bound: {upper_bound}")
print(f"IQR Anomaly Count: {orders_imputed["iqr_anomaly"].sum()}")



# Initialise Isolation Forest
iso_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

# Fit the model and predict anomalies
predictions = iso_forest.fit_predict(
    orders_imputed[anomaly_features]
)

# Convert predictions into True/False anomaly flags
orders_imputed["if_anomaly"] = predictions == -1

# Count detected anomalies
print(f"\nIsolation Forest Anomaly Count: {orders_imputed["if_anomaly"].sum()}")


# Load the ground-truth anomaly labels
anomaly_truth = pd.read_csv("data/anomaly_truth.csv")

# Inspect its structure
print(f"\nShape: {anomaly_truth.shape}")
print("\nColumns:")
print(anomaly_truth.columns.tolist())

print("\nFirst five rows:")
print(anomaly_truth.head())


# Looking-up actual anomalies using the ground-truth order IDs
orders_imputed["true_anomaly"] = orders_imputed["order_id"].isin(
    anomaly_truth["order_id"]
)

# Define the three detection methods
methods = {
    "Z-score": "zscore_anomaly",
    "IQR": "iqr_anomaly",
    "Isolation Forest": "if_anomaly"
}

# Evaluate each method against ground truth
for method, column in methods.items():

    y_true = orders_imputed["true_anomaly"]
    y_pred = orders_imputed[column]

    # Count correctly detected anomalies
    true_positives = ((y_true == True) & (y_pred == True)).sum()

    print(f"\n{method}")
    print("Flagged:", y_pred.sum())
    print("True Positives:", true_positives)
    print("Precision:", round(precision_score(y_true, y_pred), 4))
    print("Recall:", round(recall_score(y_true, y_pred), 4))
    print("F1:", round(f1_score(y_true, y_pred), 4))



# Test different contamination levels
contamination_levels = [0.005, 0.01, 0.02]

sensitivity_results = []

# Evaluate Isolation Forest at each contamination level
for contamination in contamination_levels:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(
        orders_imputed[anomaly_features]
    )

    y_pred = predictions == -1
    y_true = orders_imputed["true_anomaly"]

    tp = ((y_true) & (y_pred)).sum()

    sensitivity_results.append({
        "Contamination": contamination,
        "Flagged": y_pred.sum(),
        "True Positives": tp,
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred)
    })

# Display sensitivity results
sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nIsolation Forest Sensitivity Analysis:")
print(sensitivity_df.round(4).to_string(index=False))



# Load customer-restaurant interactions
interactions = pd.read_csv("data/interactions.csv")

# Inspect the dataset
print("\nInteractions shape:", interactions.shape)
print("\nColumns:", interactions.columns.tolist())
print("\nMissing values:")
print(interactions.isnull().sum())
print("\nFirst five rows:")
print(interactions.head())


# Count unique users and restaurants
num_users = interactions["user_id"].nunique()
num_restaurants = interactions["restaurant_id"].nunique()

# Total possible user-restaurant combinations
total_possible = num_users * num_restaurants

# Calculate actual ratings
actual_ratings = len(interactions)

# Calculate matrix sparsity
sparsity = 1 - (actual_ratings / total_possible)

print("\nNumber of users:", num_users)
print("Number of restaurants:", num_restaurants)
print("Actual ratings:", actual_ratings)
print(f"Matrix sparsity: {round(sparsity * 100, 2)}%")


# Split interactions into training and testing sets
train_interactions, test_interactions = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)

print("Training interactions:", len(train_interactions))
print("Testing interactions:", len(test_interactions))


# User-restaurant matrix using training data 
train_matrix = train_interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

print("\nTraining matrix shape:", train_matrix.shape)
print("\nSample matrix:")
print(train_matrix.head())


# Each user's average rating using training data
user_means = train_matrix.mean(axis=1)

# Subtract the user's mean from each rating
centered_matrix = train_matrix.sub(user_means, axis=0)

print("\nUser means:")
print(user_means.head())

print("\nMean-centred matrix:")
print(centered_matrix.head())


# Replace missing values with zero for similarity calculation
centered_filled = centered_matrix.fillna(0)

# Calculate cosine similarity between restaurant columns
item_similarity = pd.DataFrame(
    cosine_similarity(centered_filled.T),
    index=centered_filled.columns,
    columns=centered_filled.columns
)

print(f"\nItem similarity matrix shape: {item_similarity.shape}")
print("\nSample similarities:")
print(item_similarity.iloc[:5, :5].round(3))


# Global average rating from training data
global_mean = train_interactions["rating"].mean()


def predict_rating(user_id, restaurant_id):

    # If the user has no ratings in training data, use global mean
    if user_id not in user_means.index:
        return global_mean

    # Get this user's mean rating
    user_mean = user_means.loc[user_id]

    # Get restaurants rated by this user in training data
    rated = centered_matrix.loc[user_id].dropna()

    # Find similarities between target restaurant and rated restaurants
    similarities = item_similarity.loc[restaurant_id, rated.index]

    # Keep only positive similarities
    similarities = similarities[similarities > 0]

    # Sort by similarity (descending), then restaurant ID (ascending)
    similarities = similarities.sort_values(ascending=False, kind="stable")
    similarities = similarities.head(10)

    # If there are no positive neighbours, return user mean
    if similarities.empty:
        return user_mean

    # Get corresponding mean-centred ratings
    ratings = rated.loc[similarities.index]

    # Calculate similarity-weighted rating adjustment
    numerator = (similarities * ratings).sum()
    denominator = similarities.abs().sum()

    return user_mean + numerator / denominator


# Actual ratings from the held-out test set
y_true = test_interactions["rating"]

# Predict ratings using item-based collaborative filtering
y_pred = [
    predict_rating(row.user_id, row.restaurant_id)
    for row in test_interactions.itertuples()
]

# Global mean baseline: predict the same training mean for everyone
baseline_pred = [global_mean] * len(test_interactions)

# Calculate RMSE for both approaches
item_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
baseline_rmse = np.sqrt(mean_squared_error(y_true, baseline_pred))

print(f"\nGlobal mean baseline RMSE: {round(baseline_rmse, 4)}")
print(f"Item-based collaborative filtering RMSE: {round(item_rmse, 4)}")



# Create the full user-restaurant matrix
full_matrix = interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

# Calculate user means using all interactions
full_user_means = full_matrix.mean(axis=1)

# Mean-centre the full interaction matrix
full_centered = full_matrix.sub(full_user_means, axis=0)

# Fill missing values with zero for similarity calculation
full_centered_filled = full_centered.fillna(0)

# Calculate item-item cosine similarity
full_item_similarity = pd.DataFrame(
    cosine_similarity(full_centered_filled.T),
    index=full_centered_filled.columns,
    columns=full_centered_filled.columns
)

# Calculate global mean using all interactions
full_global_mean = interactions["rating"].mean()

print(f"\nFull matrix shape: {full_matrix.shape}")
print(f"Full similarity matrix shape: {full_item_similarity.shape}")

def predict_full_rating(user_id, restaurant_id):

    # Use global mean if the user has no ratings
    if user_id not in full_user_means.index:
        return full_global_mean

    # Get the user's mean rating
    user_mean = full_user_means.loc[user_id]

    # Get the user's mean-centred ratings
    rated = full_centered.loc[user_id].dropna()

    # Get similarities with restaurants rated by this user
    similarities = full_item_similarity.loc[restaurant_id, rated.index]

    # Keep only positive similarities
    similarities = similarities[similarities > 0]

    # Sort by similarity, then restaurant ID
    similarities = similarities.sort_values(ascending=False, kind="stable")
    similarities = similarities.head(10)

    # Fall back to user mean if no positive neighbours exist
    if similarities.empty:
        return user_mean

    # Get corresponding centred ratings
    ratings = rated.loc[similarities.index]

    # Calculate weighted rating adjustment
    numerator = (similarities * ratings).sum()
    denominator = similarities.abs().sum()

    return user_mean + numerator / denominator



# Store recommendations for the first three users
for user_id in [1, 2, 3]:

    # Find restaurants the user has not rated
    unrated_restaurants = full_matrix.loc[user_id][
        full_matrix.loc[user_id].isna()
    ].index

    # Predict ratings for unrated restaurants
    predictions = []

    for restaurant_id in unrated_restaurants:
        predicted_rating = predict_full_rating(user_id, restaurant_id)

        predictions.append((restaurant_id, predicted_rating))

    # Sort by predicted rating (descending), then restaurant ID (ascending)
    predictions.sort(key=lambda x: (-x[1], x[0]))

    # Select the top five
    top_five = predictions[:5]

    print(f"\nTop 5 recommendations for User {user_id}:")

    for restaurant_id, rating in top_five:
        print(f"Restaurant {restaurant_id}: {rating:.6f}")