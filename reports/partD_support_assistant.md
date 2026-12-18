# Support Assistant

## 1. Prompt-engineered Ticket Triage

### 1.1 Dataset and Evaluation Setup

The ticket triage system was developed using the synthetic `tickets.csv` dataset containing 600 customer support tickets across six categories:

- refund
- wrong_item
- payment_failure
- account
- delivery_delay
- food_quality

The model used was **Qwen2.5-0.5B-Instruct**, loaded locally using Hugging Face Transformers and executed on CPU.

A sample of 100 tickets was selected using `random_state=42` to ensure a consistent evaluation dataset.

Two prompt-engineering approaches were evaluated:

1. **Zero-shot prompting:** The model received instructions, the six allowed categories and the required JSON output format, without examples.
2. **Few-shot prompting:** The same instructions were provided along with six worked examples, one for each category.

The six few-shot examples were selected from unused ticket texts. Text-disjointness was verified programmatically to ensure that none of the examples appeared in the evaluation sample.

Both approaches were evaluated using the same 100 tickets.

### 1.2 Evaluation Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 0.5700 | 0.6600 |
| Invalid outputs | 0 | 0 |
| Invalid-output rate | 0.00% | 0.00% |

#### Zero-shot: Per-class metrics

| Category | Precision | Recall |
|---|---:|---:|
| refund | 1.0000 | 0.0769 |
| wrong_item | 0.5926 | 0.8889 |
| payment_failure | 0.4259 | 1.0000 |
| account | 1.0000 | 0.3846 |
| delivery_delay | 0.9231 | 0.6667 |
| food_quality | 0.0000 | 0.0000 |

#### Few-shot: Per-class metrics

| Category | Precision | Recall |
|---|---:|---:|
| refund | 1.0000 | 1.0000 |
| wrong_item | 1.0000 | 0.1111 |
| payment_failure | 0.6970 | 1.0000 |
| account | 1.0000 | 0.3846 |
| delivery_delay | 0.3846 | 0.8333 |
| food_quality | 1.0000 | 0.5333 |

### 1.3 Confusion Matrices

The following matrices use the same category order for rows (actual labels) and columns (predicted labels):

refund, wrong_item, payment_failure, account, delivery_delay, food_quality.

#### Zero-shot confusion matrix

| Actual / Predicted | Refund | Wrong item | Payment failure | Account | Delivery delay | Food quality |
|---|---:|---:|---:|---:|---:|---:|
| Refund | 1 | 0 | 12 | 0 | 0 | 0 |
| Wrong item | 0 | 16 | 1 | 0 | 1 | 0 |
| Payment failure | 0 | 0 | 23 | 0 | 0 | 0 |
| Account | 0 | 0 | 8 | 5 | 0 | 0 |
| Delivery delay | 0 | 0 | 6 | 0 | 12 | 0 |
| Food quality | 0 | 11 | 4 | 0 | 0 | 0 |

#### Few-shot confusion matrix

| Actual / Predicted | Refund | Wrong item | Payment failure | Account | Delivery delay | Food quality |
|---|---:|---:|---:|---:|---:|---:|
| Refund | 13 | 0 | 0 | 0 | 0 | 0 |
| Wrong item | 0 | 2 | 0 | 0 | 16 | 0 |
| Payment failure | 0 | 0 | 23 | 0 | 0 | 0 |
| Account | 0 | 0 | 7 | 5 | 1 | 0 |
| Delivery delay | 0 | 0 | 3 | 0 | 15 | 0 |
| Food quality | 0 | 0 | 0 | 0 | 7 | 8 |

### 1.4 Zero-shot vs Few-shot Comparison

Few-shot prompting improved overall accuracy from 57% to 66%, representing a 9-percentage-point improvement.

The examples substantially improved refund classification, with recall increasing from 7.69% to 100%. Food-quality recall also improved from 0% to 53.33%. Delivery-delay recall increased from 66.67% to 83.33%.

However, the improvement was not consistent across all categories. Wrong-item recall dropped from 88.89% to 11.11%. The few-shot model incorrectly classified 16 wrong-item tickets as delivery delays, indicating confusion between these two categories.

Payment-failure recall remained at 100% with both approaches. Account recall remained unchanged at 38.46%.

Neither approach produced invalid JSON responses or unsupported category labels during evaluation.

Overall, few-shot prompting improved classification accuracy, but category-level performance remained uneven. The results demonstrate that providing examples can improve model performance while also introducing biases towards particular categories.

## 2. Retrieval Index

### 2.1 Document Preparation and Embeddings

Loaded the 18 policy documents from `data/help_center.json`. Each document was indexed using the format `doc_id: text` to preserve policy identifiers in the searchable content.

Used the `sentence-transformers/all-MiniLM-L6-v2` embedding model to generate normalized embeddings.

- Number of documents: 18
- Embedding dimensions: 384
- Embeddings normalized to unit length.
- Verified embedding dimensions and norms using assertions.

### 2.2 Document Chunking

Used `RecursiveCharacterTextSplitter` with a chunk size of 300 characters and zero overlap.

Each policy document was split independently. The resulting index contained 18 chunks, with every document remaining a single chunk.

The longest policy text was 130 characters, while the longest indexed document (including its ID) was 142 characters. Since all policies fit within the chunk size, splitting was unnecessary. Keeping each policy intact preserves its context and avoids fragmenting self-contained policy information.

### 2.3 ChromaDB Vector Store

Stored the document IDs, indexed text, embeddings, and category metadata in a persistent ChromaDB collection.

- Collection name: `zomato_policies`
- Distance metric: Cosine
- Stored documents: 18
- Metadata field: `category`, derived from the policy ID.

The persistent database is stored locally in `chroma_store/`, which is excluded from Git. The collection can be rebuilt by running `scripts/partD_build_index.py`.

### 2.4 Metadata-Filtered Retrieval Test

Tested the index using the query:

`How long does a refund take?`

Applied a metadata filter for the `RF` category. The query returned three matching refund policies:

| Policy ID | Cosine Similarity |
|---|---:|
| ZPOL-RF-02 | 0.5617 |
| ZPOL-RF-01 | 0.5596 |
| ZPOL-RF-03 | 0.3740 |

The results confirm that metadata filtering restricts retrieval to the requested policy category.