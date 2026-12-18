import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

# Load policy documents
with open("data/help_center.json", "r", encoding="utf-8") as file:
    documents = json.load(file)

print("Number of policy documents:", len(documents))

# Load the sentence embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading embedding model...")
embedding_model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully!")



# Document preparation: Include policy IDs in indexed text
indexed_documents = [f"{doc['doc_id']}: {doc['text']}" for doc in documents]

# Embeddings: Generate normalized document vectors
embeddings = embedding_model.encode(
    indexed_documents,
    normalize_embeddings=True
)

# Validation: Check embedding dimensions and normalization
assert embeddings.shape == (18, 384), "Unexpected embedding dimensions"

vector_norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(vector_norms, 1.0, atol=1e-6), (
    "Some embeddings are not normalized"
)

print("\nEmbedding shape:", embeddings.shape)
print("All embeddings have unit length.")



# Document analysis: Compare original and indexed document lengths
original_lengths = [len(doc["text"]) for doc in documents]
indexed_lengths = [len(doc) for doc in indexed_documents]

print("\nLongest policy text:", max(original_lengths))
print("Longest indexed text:", max(indexed_lengths))

# Chunking: Split each policy document independently
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0
)

chunks = []

for document in indexed_documents:
    document_chunks = splitter.split_text(document)
    chunks.extend(document_chunks)

print("\nTotal chunks:", len(chunks))
print("All documents remain single chunks:", len(chunks) == len(documents))


# Vector database
client = chromadb.PersistentClient(path="chroma_store")

# Configure cosine distance for similarity search
collection = client.get_or_create_collection(
    name="zomato_policies",
    configuration={
        "hnsw": {"space": "cosine"}
    }
)

# Indexing: Store documents, embeddings and metadata
collection.upsert(
    ids=[doc["doc_id"] for doc in documents],
    documents=indexed_documents,
    embeddings=embeddings.tolist(),
    metadatas=[
        {"category": doc["doc_id"].split("-")[1]}
        for doc in documents
    ]
)

print("\nDocuments stored:", collection.count())


# Retrieval test
query = "How long does a refund take?"

# normalized embedding for the query
query_embedding = embedding_model.encode(
    [query],
    normalize_embeddings=True
)

# Search ChromaDB with a metadata filter
results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=5,
    where={"category": "RF"}
)

# Display retrieved policy documents and their similarity scores
print("\nMetadata-filtered retrieval results:")

for document, distance in zip(
    results["documents"][0],
    results["distances"][0]
):
    similarity = 1 - distance

    print(f"\nDocument: {document}")
    print(f"Cosine similarity: {similarity:.4f}")