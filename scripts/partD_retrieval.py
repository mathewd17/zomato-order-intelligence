import json
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer

from rank_bm25 import BM25Okapi
import re
from sentence_transformers import CrossEncoder

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load the embedding model
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load the cross-encoder reranking model
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Load the golden questions
with open(PROJECT_ROOT / "data" / "golden_set.json", encoding="utf-8") as file:
    golden_set = json.load(file)

# Connect to the persistent ChromaDB collection
client = chromadb.PersistentClient(
    path=str(PROJECT_ROOT / "chroma_store")
)
collection = client.get_collection("zomato_policies")

# Dense retrieval using cosine distance
def dense_retrieve(question, top_k=10):
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k
    )

    retrieved = []

    for doc_id, distance in zip(
        results["ids"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "doc_id": doc_id,
            "score": 1 - distance
        })

    return retrieved

# # Test dense retrieval on the first golden question
# first_question = golden_set[0]["question"]
# expected_doc = golden_set[0]["expected_doc_id"]

# results = dense_retrieve(first_question)

# print("Question:", first_question)
# print("Expected policy:", expected_doc)
# print("\nTop 5 retrieved policies:")

# for result in results[:5]:
#     print(result)


# BM25 tokenizer: split text into lowercase alphanumeric terms
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# Load policy documents for BM25
with open(PROJECT_ROOT / "data" / "help_center.json", encoding="utf-8") as file:
    documents = json.load(file)

indexed_documents = [
    f"{doc['doc_id']}: {doc['text']}" for doc in documents
]

tokenized_documents = [
    tokenize(document) for document in indexed_documents
]

bm25 = BM25Okapi(tokenized_documents)


# BM25 retrieval
def bm25_retrieve(question, top_k=10):
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    retrieved = []

    for index in ranked_indices:
        if scores[index] <= 0:
            continue

        retrieved.append({
            "doc_id": documents[index]["doc_id"],
            "score": float(scores[index])
        })

        if len(retrieved) == top_k:
            break

    return retrieved

# # Test BM25 retrieval
# print("\nBM25 Top 5 retrieved policies:")

# bm25_results = bm25_retrieve(first_question)

# for result in bm25_results[:5]:
#     print(result)


# Hybrid retrieval using Reciprocal Rank Fusion
def hybrid_retrieve(question, top_k=10):
    dense_results = dense_retrieve(question, top_k=10)
    bm25_results = bm25_retrieve(question, top_k=10)

    rrf_scores = {}

    for rank, result in enumerate(dense_results, start=1):
        doc_id = result["doc_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (60 + rank)

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["doc_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (60 + rank)

    ranked_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {"doc_id": doc_id, "score": score}
        for doc_id, score in ranked_results[:top_k]
    ]

# # Test hybrid retrieval
# print("\nHybrid RRF Top 5 retrieved policies:")

# hybrid_results = hybrid_retrieve(first_question)

# for result in hybrid_results[:5]:
#     print(result)


# Rerank hybrid retrieval results using a cross-encoder
def rerank_hybrid(question, top_k=10):
    candidates = hybrid_retrieve(question, top_k=10)

    candidate_documents = [
        next(
            document
            for document in indexed_documents
            if document.startswith(result["doc_id"] + ": ")
        )
        for result in candidates
    ]
    
    pairs = [
        (question, document)
        for document in candidate_documents
    ]

    scores = cross_encoder.predict(pairs)

    reranked = []

    for result, score in zip(candidates, scores):
        reranked.append({
            "doc_id": result["doc_id"],
            "score": float(score)
        })

    reranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return reranked[:top_k]


# # Test cross-encoder reranking
# print("\nHybrid + Cross-Encoder Top 5:")

# reranked_results = rerank_hybrid(first_question)

# for result in reranked_results[:5]:
#     print(result)


# Evaluation: Calculate expected document rank for each retriever
def get_rank(results, expected_doc_id):
    for rank, result in enumerate(results, start=1):
        if result["doc_id"] == expected_doc_id:
            return rank
    return None


# Evaluation: Run all four retrievers on the golden dataset
evaluation_results = []

for item in golden_set:
    question = item["question"]
    expected_doc_id = item["expected_doc_id"]

    dense_results = dense_retrieve(question)
    bm25_results = bm25_retrieve(question)
    hybrid_results = hybrid_retrieve(question)
    reranked_results = rerank_hybrid(question)

    evaluation_results.append({
        "expected_doc_id": expected_doc_id,
        "dense_rank": get_rank(dense_results, expected_doc_id),
        "bm25_rank": get_rank(bm25_results, expected_doc_id),
        "hybrid_rank": get_rank(hybrid_results, expected_doc_id),
        "reranked_rank": get_rank(reranked_results, expected_doc_id)
    })


# Metrics: Calculate HitRate@3 and Mean Reciprocal Rank
def calculate_metrics(rank_column):
    ranks = [
        result[rank_column]
        for result in evaluation_results
    ]

    hit_rate = sum(
        rank is not None and rank <= 3
        for rank in ranks
    ) / len(ranks)

    reciprocal_ranks = [
        1 / rank if rank is not None else 0
        for rank in ranks
    ]

    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

    return hit_rate, mrr


# Results: Display metrics for all retrievers
for name, column in [
    ("Dense", "dense_rank"),
    ("BM25", "bm25_rank"),
    ("Hybrid RRF", "hybrid_rank"),
    ("Hybrid + Cross-Encoder", "reranked_rank")
]:
    hit_rate, mrr = calculate_metrics(column)

    print(f"\n{name}")
    print(f"HitRate@3: {hit_rate:.4f}")
    print(f"MRR: {mrr:.4f}")



# Save retrieval evaluation results
with open(PROJECT_ROOT / "reports" / "partD_retrieval_results.json", "w", encoding="utf-8") as file:
    json.dump(evaluation_results, file, indent=4)

print("\nRetrieval evaluation results saved.")