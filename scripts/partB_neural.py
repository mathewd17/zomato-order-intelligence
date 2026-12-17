import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix

import joblib
from pathlib import Path

import sys
import random
import json

# Add the project root directory to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# The neural network
class CancellationMLP(nn.Module):

    def __init__(self, input_features):
        super().__init__()

        # First hidden layer: Input layer -> 64 neurons
        self.fc1 = nn.Linear(input_features, 64)
        self.bn1 = nn.BatchNorm1d(64)

        # Second hidden layer: 64 -> 32 neurons
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)

        # Output layer: 32 -> 1 neuron
        self.output = nn.Linear(32, 1)

        # ReLU activation
        self.relu = nn.ReLU()

        # Initialize all linear layers with He initialization
        for layer in [self.fc1, self.fc2, self.output]:
            nn.init.kaiming_normal_(
                layer.weight,
                mode= "fan_in",
                nonlinearity= "relu"
            )

            # Initialise biases to zero
            nn.init.zeros_(layer.bias)

    def forward(self, x):

        # First hidden layer: Linear -> BatchNorm -> ReLU
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        # Second hidden layer: Linear -> BatchNorm -> ReLU
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)

        # Output layer: No BatchNorm or ReLU
        x = self.output(x)

        return x



# Create the neural network with 32 input features
model = CancellationMLP(input_features=32)

# Method 1: Calculate parameters manually using the architecture

# Linear layers: weights + biases
linear_params = (
    (32 * 64 + 64) +   # First layer
    (64 * 32 + 32) +   # Second layer
    (32 * 1 + 1)       # Output layer
)

# Batch Normalisation: scale (gamma) + shift (beta)
bn_params = (64 * 2) + (32 * 2)

manual_count = linear_params + bn_params

# Method 2: Count parameters directly from the model
actual_count = sum(p.numel() for p in model.parameters())

print(f"\nManual parameter count: {manual_count}")
print(f"PyTorch parameter count: {actual_count}")

# Verify both methods produce the same result
assert manual_count == actual_count

print("Parameter count verification passed!")


# Load the original Part A training and test datasets
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Separate target and features
y_train = train["cancelled"]
y_test = test["cancelled"]

X_train = train.drop(columns=["cancelled"])
X_test = test.drop(columns=["cancelled"])

# Remove leakage causing columns 
leakage_columns = ["refund_issued", "delivery_time_min"]

X_train = X_train.drop(columns=leakage_columns)
X_test = X_test.drop(columns=leakage_columns)

# Load the fitted Stage 2 cancellation pipeline
cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")

# Reuse its feature engineering and preprocessing steps
X_train_transformed = cancel_pipeline[:-1].transform(X_train)
X_test_transformed = cancel_pipeline[:-1].transform(X_test)

# Convert sparse matrices to dense arrays if necessary
if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()

if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

# Convert features and targets into PyTorch tensors
X_train_tensor = torch.tensor(X_train_transformed, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32)

X_test_tensor = torch.tensor(X_test_transformed, dtype=torch.float32)

y_test_tensor = torch.tensor(y_test.to_numpy(), dtype=torch.float32)

print(f"Training data: {X_train_tensor.shape}")
print(f"Test data: {X_test_tensor.shape}")


# Calculate positive class weight to account for cancellation imbalance
positive_count = (y_train_tensor == 1).sum()
negative_count = (y_train_tensor == 0).sum()

pos_weight = negative_count / positive_count

# Binary cross-entropy loss that accepts raw logits
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print(f"\nPositive class weight: {pos_weight.item()}")
print("Loss function and optimizer configured.")


# Split training data into 80% training and 20% validation
X_train_part, X_val, y_train_part, y_val = train_test_split(
    X_train_tensor,
    y_train_tensor,
    test_size=0.20,
    random_state=42,
    stratify=y_train_tensor
)

# Create a dataset from the training portion
train_dataset = TensorDataset(X_train_part, y_train_part)

# Seeded generator for reproducible shuffling
generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True,
    generator=generator
)


# Display the resulting dataset sizes
print(f"\nTraining samples: {len(X_train_part)}")
print(f"Validation samples: {len(X_val)}")
print(f"Batches per epoch: {len(train_loader)}")


# Train the model for one epoch
def train_one_epoch(model, train_loader, criterion, optimizer):

    model.train()  # Enable training mode

    total_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()  # Clear previous gradients

        logits = model(X_batch).squeeze(1)  # Forward pass

        loss = criterion(logits, y_batch)  # Calculate loss

        loss.backward()  # Calculate gradients

        optimizer.step()  # Update model weights

        total_loss += loss.item()

    return total_loss / len(train_loader)


# Evaluate the model on validation data
def evaluate_model(model, X_val, y_val, criterion):

    model.eval()  # Enable evaluation mode

    with torch.no_grad():

        logits = model(X_val).squeeze(1)

        loss = criterion(logits, y_val)

        probabilities = torch.sigmoid(logits)

        val_pr_auc = average_precision_score(y_val.numpy(), probabilities.numpy())

    return loss.item(), val_pr_auc


# Initialize a fresh model for training
model = CancellationMLP(input_features=32)

# Recalculate positive class weight for the training portion
positive_count = (y_train_part == 1).sum()
negative_count = (y_train_part == 0).sum()

pos_weight = negative_count / positive_count

# Configure loss function and optimizer
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Reduce learning rate when validation PR-AUC stops improving
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)


# Maximum number of training epochs
max_epochs = 60

# Stop if validation PR-AUC doesn't improve for 8 consecutive epochs
early_stopping_patience = 8
epochs_without_improvement = 0

best_val_pr_auc = 0.0

print("\nEpoch Progress Log:")

# Train the model
for epoch in range(max_epochs):

    # Train for one epoch
    train_loss = train_one_epoch(
        model, train_loader, criterion, optimizer
    )

    # Evaluate on validation data
    val_loss, val_pr_auc = evaluate_model(
        model, X_val, y_val, criterion
    )

    # Update learning rate based on validation PR-AUC
    scheduler.step(val_pr_auc)

    # Read the current learning rate
    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch + 1:02d}/{max_epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val PR-AUC: {val_pr_auc:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    # Save the model whenever validation PR-AUC improves
    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            "models/cancel_mlp.pt"
        )

    else:
        epochs_without_improvement += 1

    # Stop training if validation performance stops improving
    if epochs_without_improvement >= early_stopping_patience:

        print("Early stopping triggered.")
        break



# Create a fresh model
reloaded_model = CancellationMLP(input_features=32)

# Load the best checkpoint into both models
checkpoint = torch.load(
    "models/cancel_mlp.pt",
    weights_only=True
)

model.load_state_dict(checkpoint)
reloaded_model.load_state_dict(checkpoint)

# Set both models to evaluation mode
model.eval()
reloaded_model.eval()

# Generate validation logits without calculating gradients
with torch.no_grad():
    original_logits = model(X_val)
    reloaded_logits = reloaded_model(X_val)

# Verify that both models produce identical logits
assert torch.allclose(original_logits, reloaded_logits, atol=1e-6)

print("\nCheckpoint verification passed!")



# Generate cancellation probabilities using the best MLP checkpoint
reloaded_model.eval()

with torch.no_grad():
    mlp_logits = reloaded_model(X_test_tensor)
    mlp_probabilities = torch.sigmoid(mlp_logits).squeeze(1)

# Convert probabilities to NumPy for evaluation
mlp_probabilities = mlp_probabilities.numpy()

print(f"\nMLP test probabilities generated: {mlp_probabilities.shape}")


# Generate cancellation probabilities using the Stage 2 model
cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")

# Use the same test features prepared earlier
stage2_probabilities = cancel_pipeline.predict_proba(X_test)[:, 1]

print(f"Stage 2 test probabilities generated: {stage2_probabilities.shape}")



# Load the Stage 2 business decision threshold
with open("models/cancel_threshold.json", "r") as file:
    threshold_config = json.load(file)

threshold = threshold_config["threshold"]

# Convert probabilities into binary predictions
mlp_predictions = (mlp_probabilities >= threshold).astype(int)

stage2_predictions = (stage2_probabilities >= threshold).astype(int)

print(f"Decision threshold: {threshold}")

# Calculate PR-AUC for both models
mlp_pr_auc = average_precision_score(y_test, mlp_probabilities)
stage2_pr_auc = average_precision_score(y_test, stage2_probabilities)

# Calculate precision and recall
mlp_precision = precision_score(y_test, mlp_predictions, zero_division=0)
mlp_recall = recall_score(y_test, mlp_predictions)

stage2_precision = precision_score(y_test, stage2_predictions, zero_division=0)
stage2_recall = recall_score(y_test, stage2_predictions)

print("\nMLP:")
print(f"PR-AUC: {mlp_pr_auc}")
print(f"Precision: {mlp_precision}")
print(f"Recall: {mlp_recall}")

print("\nStage 2 Logistic Regression:")
print(f"PR-AUC: {stage2_pr_auc}")
print(f"Precision: {stage2_precision}")
print(f"Recall: {stage2_recall}")


# Business costs
FN_COST = 120
FP_COST = 15

# Calculate confusion matrices
mlp_cm = confusion_matrix(y_test, mlp_predictions)
stage2_cm = confusion_matrix(y_test, stage2_predictions)

# Extract false positives and false negatives
mlp_tn, mlp_fp, mlp_fn, mlp_tp = mlp_cm.ravel()
stage2_tn, stage2_fp, stage2_fn, stage2_tp = stage2_cm.ravel()

# Calculate cost per 1,000 orders
total_test_orders = len(y_test)

mlp_cost = (
    (mlp_fn * FN_COST + mlp_fp * FP_COST)
    / total_test_orders * 1000
)

stage2_cost = (
    (stage2_fn * FN_COST + stage2_fp * FP_COST)
    / total_test_orders * 1000
)

print("\nMLP:")
print("False Positives:", mlp_fp)
print("False Negatives:", mlp_fn)
print("Cost per 1,000 orders: ₹", round(mlp_cost, 2))

print("\nStage 2 Logistic Regression:")
print("False Positives:", stage2_fp)
print("False Negatives:", stage2_fn)
print("Cost per 1,000 orders: ₹", round(stage2_cost, 2))