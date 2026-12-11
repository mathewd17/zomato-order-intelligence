import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# loading training and testing datasets
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

#calculate the mean delivery time from the training dataset only
baseline_mean = train["delivery_time_min"].mean()

# Predict the same mean for every test order
baseline_predictions = np.full(len(test), baseline_mean)

# calculate the RMSE for the baseline model
baseline_rmse = np.sqrt(
    mean_squared_error(test["delivery_time_min"], baseline_predictions)
)

# Calculate the target RMSE for a 30% reduction
target_rmse = baseline_rmse * 0.7

print("Baseline Mean:", round(baseline_mean, 2))
print("Baseline Test RMSE:", round(baseline_rmse, 2))
print("Target RMSE (30% reduction):", round(target_rmse, 2))