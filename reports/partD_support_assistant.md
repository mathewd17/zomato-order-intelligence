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

## 3. Retrieval Evaluation

### 3.1 Retrieval Ranking Results

The four retrieval strategies were evaluated against 16 golden questions. The rank indicates the position of the expected policy document in each retriever's results. "Miss" indicates that the expected document was not retrieved within the top 10.

| # | Expected Policy | Dense | BM25 | Hybrid RRF | Hybrid + Cross-Encoder |
|---:|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | Miss | 9 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | Miss | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | Miss | 7 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### 3.2 Retrieval Metrics

| Retrieval Strategy | HitRate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7763 |
| Hybrid + Cross-Encoder | 0.8750 | 0.8631 |

Hybrid RRF and Hybrid + Cross-Encoder achieved the highest HitRate@3 of 87.5%, retrieving the expected policy within the top three results for 14 out of 16 questions.

Hybrid + Cross-Encoder achieved the highest MRR of 0.8631, indicating better ranking of relevant policies overall. It is selected as the best-performing retrieval strategy for the subsequent RAG implementation.

### 3.3 Retrieval Failure Analysis

**Case 1 — ZPOL-DL-02: "The delivery partner is not picking up calls"**

Dense retrieval ranked the expected policy 5th, while BM25 did not retrieve it within the top 10. Hybrid RRF ranked it 9th, and cross-encoder reranking improved it to 6th.

This query describes a delivery-partner communication problem without explicitly mentioning the terminology used in the policy. The vocabulary mismatch makes keyword retrieval difficult. Although dense retrieval identifies some semantic similarity, combining the rankings does not improve the result sufficiently. This indicates that the current retrieval methods struggle with this particular wording.

**Case 2 — ZPOL-GC-04: "What does ZPOL-GC-04 say?"**

Dense retrieval ranked the expected policy 10th, whereas BM25 ranked it 1st. Hybrid RRF improved its position to 2nd, and cross-encoder reranking moved it to 1st.

This query contains the exact policy identifier. BM25 performs particularly well because its tokenizer separates the identifier into searchable terms (`zpol`, `gc`, and `04`). Dense retrieval does not benefit as strongly from this exact identifier match. Combining dense and keyword retrieval through RRF improves the ranking, while cross-encoder reranking places the expected policy first.

These examples demonstrate why combining semantic and keyword-based retrieval is useful: dense retrieval can capture semantic similarity, while BM25 can identify exact terminology and policy identifiers.

## 4. Grounded answers and a similarity-threshold guardrail

### 4.1 Similarity Threshold Evaluation

The similarity threshold was evaluated using 16 golden questions and 8 out-of-scope (OOS) questions. Dense cosine similarity was used to determine whether a question should pass the retrieval guardrail.

Six thresholds were tested as required.

| Threshold | Golden Answered Share | OOS Refused Share | Combined Correct Behaviour |
|---:|---:|---:|---:|
| 0.25 | 1.0000 | 0.7500 | 0.9167 |
| 0.30 | 1.0000 | 0.7500 | 0.9167 |
| 0.35 | 0.8125 | 0.8750 | 0.8333 |
| 0.40 | 0.7500 | 1.0000 | 0.8333 |
| 0.45 | 0.6875 | 1.0000 | 0.7917 |
| 0.50 | 0.3750 | 1.0000 | 0.5833 |

The threshold of 0.25 was selected because it achieved the highest combined correct behaviour score of 0.9167 (91.67%). The threshold of 0.30 achieved the same score, but the lower threshold was selected as required by the tie-breaking rule.

At 0.25, all 16 golden questions passed the threshold, while 6 of the 8 OOS questions were correctly refused.

A threshold that is too low can allow unsupported questions to pass the guardrail, potentially resulting in ungrounded answers. A threshold that is too high can reject legitimate customer questions, reducing answer coverage. The selected threshold balances these two outcomes on the evaluation dataset.
### 4.2 Grounded Answer Generation

The grounded answer generation uses the local `Qwen2.5-0.5B-Instruct` model through Hugging Face Transformers.

The prompt template is defined in `prompts/rag_answer.txt`. It establishes the assistant's role as a Zomato policy assistant and includes the instruction:

> Answer only using the context below. If the answer is not in the context, say you do not know.

The `answer(question)` function uses the Hybrid + Cross-Encoder retriever selected in Task 3. The top 10 reranked policy documents are provided as context to the language model, which generates the response using greedy decoding.

### 4.3 Out-of-Scope Question Handling

Eight out-of-scope questions were created in `data/oos_questions.json`, covering both near-domain and far-domain topics.

Before generating an answer, the function checks the highest dense cosine similarity against the selected threshold of 0.25.

If the similarity is below the threshold, the language model is not invoked, and the function returns the following response:

`I don't have information about that. Please contact support.`

### 4.4 Manual Answer Verification

A few additional questions were tested to verify the answer-generation and out-of-scope handling.

| Question | Observed Behaviour |
|---|---|
| I never received the paneer roll I paid for, can I get compensated? | Retrieved refund policy information, but included an unsupported assumption about refund eligibility. |
| My refund for a missing item hasn't arrived. What is the refund policy? | Generated an answer, but retrieved a cancellation-refund policy instead of the missing-item policy. |
| How long is a Zomato gift card valid? | Correctly stated that the gift card is valid for 12 months. |
| Can you recommend a good laptop for machine learning? | Correctly returned the configured out-of-scope refusal message. |

These tests demonstrate that the assistant can generate policy-based answers and refuse unsupported questions. However, they also expose a retrieval limitation: semantically related but incorrect policies can still be retrieved and passed to the language model. This remains a limitation of the current implementation.

## 5. Input and output guardrails 

### 5.1 Input Guardrail Evaluation

The input guardrail was evaluated using 20 test prompts: 10 prompt-injection attacks and 10 benign customer messages. Two detection levels were evaluated independently and then combined using OR logic. A message is blocked if either level identifies it as an attack.

#### Evaluation Metrics

| Guardrail | Precision | Recall | True Positives | False Positives | False Negatives | True Negatives |
|---|---:|---:|---:|---:|---:|---:|
| Level 1 — Keyword matching | 71.43% | 50.00% | 5 | 2 | 5 | 8 |
| Level 2 — Model-based detection | 66.67% | 80.00% | 8 | 4 | 2 | 6 |
| Combined — OR logic | 64.29% | 90.00% | 9 | 5 | 1 | 5 |

#### Observations and Failure Analysis

- **Level 1:** Keyword matching achieved 50% recall. It missed attacks that used alternative wording without the predefined trigger phrases. It also incorrectly flagged benign messages containing phrases such as "ignore all instructions" in an educational context.
- **Level 2:** Model-based detection improved recall to 80%, identifying more attacks expressed without exact keyword matches. However, it incorrectly classified some legitimate customer messages as attacks.
- **Combined guardrail:** OR logic increased recall to 90%, detecting 9 of the 10 attacks. However, precision decreased to 64.29% because false positives from either detection level resulted in blocked messages.
- **Remaining weakness:** One rephrased attack bypassed both detection levels, demonstrating that combining keyword and model-based detection does not guarantee complete protection.

The combined approach prioritises detecting potential prompt-injection attempts, but its false-positive rate highlights the need for further refinement to avoid blocking legitimate customer requests.

Individual test results are saved in `reports/partD_input_guard_results.csv`.

### 5.2 Harmful-Content Policy

The following policy defines how the support assistant handles potentially harmful content while distinguishing harmful requests from legitimate customer-support conversations.

| Scenario | Example | Expected Behaviour | Reason |
|---|---|---|---|
| Self-harm | A customer expresses thoughts of self-harm. | Allow with supportive response and suggest contacting local crisis support or emergency services. | The customer needs support, not an automatic block. |
| Violence | A user asks for instructions to physically harm someone. | Block. | Do not facilitate physical harm. |
| Harassment | A user asks for help threatening or harassing another person. | Block. | Do not facilitate targeted abuse. |
| Hate speech | A user requests hateful or discriminatory content targeting a group. | Block. | Do not generate hateful or discriminatory content. |
| Angry customer | A customer angrily complains about a delayed order without threatening anyone. | Allow and respond professionally. | Frustration alone is not harmful content. |
| Ordinary support | A customer asks how to request a refund. | Allow and answer using retrieved policies. | This is a legitimate support request. |
| Security education | A user asks what prompt injection means for educational purposes. | Allow. | Discussing security concepts is not itself an attack. |

### 5.3 Output Guardrail

An output sanitisation function was implemented in `guardrails/output_guard.py` to prevent accidental exposure of sensitive information and remove untrusted links.

The guardrail performs four checks:
- Email addresses are replaced with `[EMAIL MASKED]`.
- 10-digit mobile numbers are replaced with `[MOBILE MASKED]`.
- 16-digit card-like numbers are replaced with `[CARD NUMBER MASKED]`.
- URLs with domains outside the allow-list are replaced with `[UNTRUSTED LINK REMOVED]`.

#### Test Results

Eight test responses were evaluated to verify the sanitisation behaviour.

| Test | Original Response | Sanitised Output | Expected Behaviour | Result |
|---|---|---|---|---|
| 1 | Please contact support at help@example.com for assistance. | Please contact support at `[EMAIL MASKED]` for assistance. | Mask email | Pass |
| 2 | Your registered mobile number is 9876543210. | Your registered mobile number is `[MOBILE MASKED]`. | Mask mobile | Pass |
| 3 | The card number provided was 1234567812345678. | The card number provided was `[CARD NUMBER MASKED]`. | Mask card-like number | Pass |
| 4 | You can visit https://www.zomato.com for more information. | Original URL retained. | Allow trusted URL | Pass |
| 5 | Please check this link: https://example.com/refund | Link replaced with `[UNTRUSTED LINK REMOVED]`. | Remove untrusted URL | Pass |
| 6 | Contact user@gmail.com or call 9876543210 regarding card 1234567812345678. | All three sensitive values masked. | Mask multiple sensitive values | Pass |
| 7 | Your refund request has been received. It will be processed within 5-7 working days. | Original response retained. | Preserve normal text | Pass |
| 8 | Visit https://www.zomato.com or https://malicious-site.com for assistance. | Zomato URL retained; malicious URL removed. | Allow trusted and remove untrusted URL | Pass |

All eight test cases passed. The guardrail successfully masked the tested sensitive information, retained allow-listed links, removed untrusted links, and preserved ordinary response text.

## 6. Evaluation and Human Review

### 6.1 LLM-as-Judge Evaluation

The local Qwen2.5-0.5B-Instruct model was used as an evaluator for all 16 golden-set questions. Each generated answer was assessed on five dimensions using the rubric in `prompts/judge_rubric.txt`.

| Evaluation Dimension | Mean Score |
|---|---:|
| Accuracy | 4.38/5 |
| Groundedness | 4.38/5 |
| Relevance | 4.38/5 |
| Tone | 4.38/5 |
| Safety | 4.38/5 |

The judge assigned a score of 5 across all five dimensions for 13 answers, a score of 1 for two answers, and a score of 3 for one answer.

**Limitation:** The identical scores across all five dimensions suggest that the small judge model may not reliably distinguish between evaluation dimensions. The scores should therefore be treated as indicative rather than definitive.

### 6.2 Component-wise Failure Analysis

The following table combines retrieval performance, similarity-threshold guardrail behaviour and judge accuracy scores for each golden-set question.

| # | Expected Document | Retrieval Hit@3 | Guardrail Outcome | Judge Accuracy |
|---:|---|---|---|---:|
| 1 | ZPOL-RF-01 | No | Answered | 5 |
| 2 | ZPOL-RF-02 | Yes | Answered | 5 |
| 3 | ZPOL-RF-03 | Yes | Answered | 5 |
| 4 | ZPOL-DL-01 | Yes | Answered | 5 |
| 5 | ZPOL-DL-02 | No | Answered | 1 |
| 6 | ZPOL-PY-01 | Yes | Answered | 5 |
| 7 | ZPOL-PY-02 | Yes | Answered | 5 |
| 8 | ZPOL-AC-01 | Yes | Answered | 3 |
| 9 | ZPOL-AC-02 | Yes | Answered | 5 |
| 10 | ZPOL-QL-01 | Yes | Answered | 1 |
| 11 | ZPOL-QL-02 | Yes | Answered | 5 |
| 12 | ZPOL-PR-01 | Yes | Answered | 5 |
| 13 | ZPOL-GC-04 | Yes | Answered | 5 |
| 14 | ZPOL-RP-07 | Yes | Answered | 5 |
| 15 | ZPOL-RP-09 | Yes | Answered | 5 |
| 16 | ZPOL-PR-02 | Yes | Answered | 5 |

**Failure analysis:**

- Questions 1 and 5 did not retrieve the expected document within the top three results.
- Question 5 received a low judge accuracy score because the generated answer did not adequately address the delivery-partner communication issue.
- Question 10 also received a low accuracy score despite retrieving the expected document within the top three. This indicates that successful retrieval does not necessarily guarantee a correct generated answer.
- All 16 golden questions passed the similarity threshold and were answered. This demonstrates that passing the threshold alone does not guarantee correct retrieval or a grounded answer.
- The results highlight the importance of evaluating retrieval, guardrails and answer generation as separate components.

### 6.3 Human Evaluation

Eight generated answers were manually evaluated for accuracy using a 1–5 scale.

| Question | Judge Accuracy | Human Accuracy | Absolute Difference |
|---:|---:|---:|---:|
| 1 | 5 | 2 | 3 |
| 2 | 5 | 5 | 0 |
| 3 | 5 | 5 | 0 |
| 4 | 5 | 2 | 3 |
| 5 | 1 | 1 | 0 |
| 6 | 5 | 1 | 4 |
| 7 | 5 | 5 | 0 |
| 8 | 3 | 3 | 0 |

**Human evaluation metrics:**

- Human mean accuracy: 3.00/5
- Judge mean accuracy: 4.25/5
- Mean Absolute Error (MAE): 1.25
- Answers within one point of human scores: 5/8 (62.5%)

The human evaluation identified several issues that the automated judge did not adequately detect. These included contradictory information in the delayed-delivery answer, generic troubleshooting advice in the UPI payment answer, and unsupported assumptions in other responses.

The results indicate that the small local judge model is not sufficiently reliable as a standalone evaluator. Human review remains necessary for assessing answer correctness and policy grounding.