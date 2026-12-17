## 1. Neural Network Architecture 

A Multi-Layer Perceptron (MLP) was developed using PyTorch to predict order cancellation risk.

The network uses the following architecture:

| Layer | Configuration | Output Features |
|---|---|---:|
| Input | Transformed Stage 2 features | 32 |
| Hidden Layer 1 | Linear + BatchNorm + ReLU | 64 |
| Hidden Layer 2 | Linear + BatchNorm + ReLU | 32 |
| Output Layer | Linear (raw logits) | 1 |

**Architecture details:**
- The network accepts 32 preprocessed input features from the Stage 2 pipeline.
- Both hidden layers use Batch Normalization followed by ReLU activation.
- The output layer produces raw logits without Batch Normalization or ReLU.
- He (Kaiming) initialization is used for the linear layer weights.
- Linear layer biases are initialized to zero.

### Parameter Count Verification

The trainable parameters were calculated manually and verified using PyTorch.

| Component | Calculation | Parameters |
|---|---:|---:|
| First Linear Layer | (32 × 64) + 64 | 2,112 |
| Second Linear Layer | (64 × 32) + 32 | 2,080 |
| Output Layer | (32 × 1) + 1 | 33 |
| First BatchNorm | 64 × 2 | 128 |
| Second BatchNorm | 32 × 2 | 64 |
| **Total** | | **4,417** |

The manual parameter count matched the PyTorch parameter count of 4,417.

## 2. Loss Function and Optimizer

Cancellation is an imbalanced classification problem, with cancelled orders representing the minority class.

Weighted Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`) was used to give greater importance to the positive class.

The positive class weight was calculated as:

`Number of non-cancelled orders / Number of cancelled orders`

The initial full training dataset produced a positive class weight of approximately 14.28. The weight was recalculated using the training portion after the validation split.

The Adam optimizer was configured with an initial learning rate of 0.001.

## 3. Data Preparation and DataLoader 

The same Part A training and test split and fitted Stage 2 feature engineering and preprocessing pipeline were reused.

The final transformed datasets contained 32 features.

| Dataset | Samples | Features |
|---|---:|---:|
| Original Training Dataset | 9,568 | 32 |
| Test Dataset | 2,392 | 32 |

The training dataset was further divided using a stratified 80:20 split with `random_state=42`.

| Subset | Samples |
|---|---:|
| Training | 7,654 |
| Validation | 1,914 |

A PyTorch DataLoader was configured with:
- Batch size: 256
- Shuffle: True
- Batches per epoch: 30
- Random seed: 42 (using a seeded PyTorch generator for reproducible shuffling)

Random seeds were also configured for Python, NumPy, and PyTorch to ensure reproducible model initialization and training.
The validation dataset was kept separate from gradient-based training.

## 4. Model Training and Early Stopping 

The network was trained using the following configuration:

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | Weighted BCE with Logits |
| Maximum Epochs | 60 |
| Early Stopping Patience | 8 |
| Scheduler | ReduceLROnPlateau |
| Scheduler Mode | Maximize validation PR-AUC |
| Learning Rate Reduction Factor | 0.5 |
| Random Seed | 42 |

### Epoch Results

The following results are from the reproducible training run.

| Epoch | Train Loss | Validation Loss | Validation PR-AUC | Learning Rate |
|---:|---:|---:|---:|---:|
| 1 | 1.2593 | 1.1533 | 0.1566 | 0.001000 |
| 2 | 1.1336 | 1.1110 | 0.1953 | 0.001000 |
| 3 | 1.0790 | 1.0944 | 0.2181 | 0.001000 |
| 4 | 1.0449 | 1.0843 | 0.2255 | 0.001000 |
| 5 | 1.0152 | 1.0889 | 0.2357 | 0.001000 |
| 6 | 0.9887 | 1.0798 | 0.2370 | 0.001000 |
| 7 | 0.9725 | 1.0796 | **0.2380** | 0.001000 |
| 8 | 0.9524 | 1.0920 | 0.2332 | 0.001000 |
| 9 | 0.9314 | 1.0961 | 0.2315 | 0.001000 |
| 10 | 0.9150 | 1.1063 | 0.2275 | 0.001000 |
| 11 | 0.9080 | 1.0952 | 0.2316 | 0.000500 |
| 12 | 0.8837 | 1.1111 | 0.2267 | 0.000500 |
| 13 | 0.8728 | 1.1102 | 0.2252 | 0.000500 |
| 14 | 0.8705 | 1.1167 | 0.2215 | 0.000500 |
| 15 | 0.8648 | 1.1201 | 0.2206 | 0.000250 |

The best validation PR-AUC was **0.2380 at epoch 7**.

The learning rate was reduced twice when validation performance stopped improving. Training stopped at epoch 15 because validation PR-AUC had not improved for eight consecutive epochs.

The best-performing model checkpoint was saved at:

`models/cancel_mlp.pt`

### Checkpoint Verification

The saved checkpoint was loaded into a freshly initialized MLP with the same architecture.

Validation logits from the original and reloaded models were compared using `torch.allclose()` with a tolerance of `1e-6`.

The assertion passed, confirming that the saved checkpoint could be successfully restored and reproduced identical validation logits.

## 5. Final Test Evaluation and Model Comparison 

The best MLP checkpoint and the Stage 2 Logistic Regression model were evaluated on the same untouched test dataset containing 2,392 orders.

The Stage 2 decision threshold of 0.12, previously selected using out-of-fold predictions based on business costs, was applied consistently to both models.

### Evaluation Metrics

| Metric | Neural Network (MLP) | Stage 2 Logistic Regression |
|---|---:|---:|
| PR-AUC | 0.2603 | **0.3278** |
| Precision | 0.0722 | **0.2457** |
| Recall | **0.9809** | 0.5414 |
| False Positives | 1,978 | **261** |
| False Negatives | **3** | 72 |
| Cost per 1,000 Orders (INR) | 12,554.35 | **5,248.75** |

### Business Cost Calculation

The following business costs were used:

- False Negative: INR 120
- False Positive: INR 15

The cost per 1,000 orders was calculated using:

`((False Negatives × 120) + (False Positives × 15)) / Total Test Orders × 1000`

The MLP achieved very high recall but generated a substantial number of false positives. Its operating cost was approximately 2.39 times that of Logistic Regression.

## 6. Recommendation

Logistic Regression is recommended for deployment. Although the neural network achieves substantially higher recall (98.09%), it generates many false positives, resulting in a significantly higher operating cost. Logistic Regression achieves better PR-AUC (0.3278), higher precision (24.57%), and a lower business cost of INR 5,248.75 per 1,000 orders compared with INR 12,554.35 for the MLP.

The neural network does not provide sufficient predictive or economic improvement to justify its additional complexity. Logistic Regression is also easier to interpret and maintain. Therefore, the Stage 2 Logistic Regression model remains the preferred solution.