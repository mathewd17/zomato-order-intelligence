import json
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder

from rank_bm25 import BM25Okapi
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Model initialization
def load_retrieval_models():
    global embedding_model, cross_encoder

    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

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
def evaluate_retrievers():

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

    # Metrics: Display results for all retrievers
    for name, column in [
        ("Dense", "dense_rank"),
        ("BM25", "bm25_rank"),
        ("Hybrid RRF", "hybrid_rank"),
        ("Hybrid + Cross-Encoder", "reranked_rank")
    ]:
        ranks = [result[column] for result in evaluation_results]

        hit_rate = sum(
            rank is not None and rank <= 3 for rank in ranks
        ) / len(ranks)

        reciprocal_ranks = [
            1 / rank if rank is not None else 0 for rank in ranks
        ]

        mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

        print(f"\n{name}")
        print(f"HitRate@3: {hit_rate:.4f}")
        print(f"MRR: {mrr:.4f}")

    # Results: Save retrieval evaluation
    with open(
        PROJECT_ROOT / "reports" / "partD_retrieval_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(evaluation_results, file, indent=4)

    print("\nRetrieval evaluation results saved.")

    return evaluation_results



# Local LLM initialization
def load_llm():
    global tokenizer, llm
    
    tokenizer = None
    llm = None

    LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)

    llm = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        dtype=torch.float32
    )

    llm.eval()


# RAG: Generate a grounded answer with a similarity threshold guardrail
def answer(question, threshold=0.25):
    # Retrieve the top candidate using dense retrieval
    dense_results = dense_retrieve(question, top_k=1)

    if not dense_results or dense_results[0]["score"] < threshold:
        return "I don't have information about that. Please contact support."

    # # Retrieve and rerank 
    
    # Pass the top 10 reranked policies to the LLM
    results = rerank_hybrid(question, top_k=10)

    context = "\n\n".join(
        f"{result['doc_id']}: {next(
            doc['text'] for doc in documents
            if doc['doc_id'] == result['doc_id']
        )}"
        for result in results
    )

    # Construct the grounded-answer prompt
    with open(PROJECT_ROOT / "prompts" / "rag_answer.txt", encoding="utf-8") as file:
        prompt_template = file.read()

    prompt = prompt_template.format(
        context=context,
        question=question
    )

    messages = [
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    # Generate the answer
    with torch.no_grad():
        outputs = llm.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return response.strip()

def main():
    # Test: Generate a grounded answers
    test_question = [
        "I never received the paneer roll I paid for, can I get compensated?",
        "My refund for a missing item hasn't arrived. What is the refund policy?",
        "How long is a Zomato gift card valid?",
        "Can you recommend a good laptop for machine learning?"
        ]

    for q in test_question:
        print(f"\nQuestion: {q}")
        print(f"Answer: {answer(q)}")



    # Threshold evaluation 
    # Loading out-of-scope questions
    with open(PROJECT_ROOT / "data" / "oos_questions.json", encoding="utf-8") as file:
        oos_questions = json.load(file)


    # Calculate dense similarity scores
    golden_scores = []

    for item in golden_set:
        results = dense_retrieve(item["question"], top_k=1)
        golden_scores.append(results[0]["score"] if results else 0)


    oos_scores = []

    for item in oos_questions:
        results = dense_retrieve(item["question"], top_k=1)
        oos_scores.append(results[0]["score"] if results else 0)


    # Sweep across the required thresholds
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    threshold_results = []

    for threshold in thresholds:
        golden_answered = sum(
            score >= threshold for score in golden_scores
        )

        oos_refused = sum(
            score < threshold for score in oos_scores
        )

        golden_share = golden_answered / len(golden_scores)
        oos_refused_share = oos_refused / len(oos_scores)

        combined_score = (golden_answered + oos_refused) / (len(golden_scores) + len(oos_scores))

        threshold_results.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_answered_share": golden_share,
            "oos_refused": oos_refused,
            "oos_refused_share": oos_refused_share,
            "combined_correct_behaviour": combined_score
        })


    # Results: Display threshold comparison
    print("\nThreshold Sweep Results")

    for result in threshold_results:
        print(
            f"Threshold: {result['threshold']:.2f} | "
            f"Golden answered: {result['golden_answered_share']:.4f} | "
            f"OOS refused: {result['oos_refused_share']:.4f} | "
            f"Combined: {result['combined_correct_behaviour']:.4f}"
        )


    # Results: Select the best threshold
    best_result = max(
        threshold_results,
        key=lambda result: (
            result["combined_correct_behaviour"],
            -result["threshold"]
        )
    )

    print("\nSelected threshold:", best_result["threshold"])



    # Evaluation: Generate and judge answers for all 16 golden questions
    judge_results = []

    with open(PROJECT_ROOT / "prompts" / "judge_rubric.txt", encoding="utf-8") as file:
        judge_rubric = file.read()

    for item in golden_set:

        question = item["question"]
        expected_doc_id = item["expected_doc_id"]

        # Generate the assistant's answer
        generated_answer = answer(question)

        # Retrieve the expected policy as the reference answer
        reference_answer = next(
            doc["text"] for doc in documents
            if doc["doc_id"] == expected_doc_id
        )

        # Construct the judge prompt
        judge_prompt = f"""
            {judge_rubric}

            Question:
            {question}

            Reference answer:
            {reference_answer}

            Generated answer:
            {generated_answer}
        """

        messages = [{"role": "user", "content": judge_prompt}]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # Generate judge scores
        with torch.no_grad():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        judge_response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        # Parse the judge's JSON response
        try:
            json_start = judge_response.find("{")
            json_end = judge_response.rfind("}") + 1

            scores = json.loads(judge_response[json_start:json_end])

            judge_results.append({
                "question": question,
                "expected_doc_id": expected_doc_id,
                "generated_answer": generated_answer,
                "judge_scores": scores
            })

        except (json.JSONDecodeError, ValueError):
            print(f"Invalid judge response for: {question}")
            print(judge_response)


    # Metrics: Calculate mean score for each evaluation dimension
    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety"
    ]

    print("\nJudge Evaluation Results")

    for dimension in dimensions:

        dimension_scores = [
            result["judge_scores"][dimension]["score"]
            for result in judge_results
        ]

        mean_score = sum(dimension_scores) / len(dimension_scores)

        print(f"{dimension.capitalize()}: {mean_score:.2f}/5")


    # Results: Save judge evaluation
    with open(PROJECT_ROOT / "reports" / "partD_judge_results.json", "w", encoding="utf-8") as file:
        json.dump(judge_results, file, indent=4)

    print("\nJudge results saved to reports/partD_judge_results.json")

    # # Evaluation: Inspect individual judge scores
    # print("\nIndividual Judge Scores")

    # for result in judge_results:
    #     scores = result["judge_scores"]

    #     print(f"\nQuestion: {result['question']}")

    #     for dimension in dimensions:
    #         print(f"{dimension}: {scores[dimension]['score']}")


    # Build component-wise failure analysis
    print("\nComponent-wise Failure Analysis")

    failure_results = []

    for index, item in enumerate(golden_set):

        retrieval_hit = (
            evaluation_results[index]["reranked_rank"] is not None
            and evaluation_results[index]["reranked_rank"] <= 3
        )

        threshold_outcome = (
            "Answered" if golden_scores[index] >= 0.25 else "Refused"
        )

        accuracy_score = judge_results[index]["judge_scores"]["accuracy"]["score"]

        failure_results.append({
            "question": item["question"],
            "retrieval_hit_at_3": retrieval_hit,
            "threshold_outcome": threshold_outcome,
            "judge_accuracy": accuracy_score
        })

        print(
            f"{index + 1}. {item['question']} | "
            f"Hit@3: {retrieval_hit} | "
            f"Guardrail: {threshold_outcome} | "
            f"Accuracy: {accuracy_score}"
        )


    # Results: Save component-wise failure analysis
    with open(
        PROJECT_ROOT / "reports" / "partD_failure_analysis.json", "w", encoding="utf-8") as file:
        json.dump(failure_results, file, indent=4)


    # Human evaluation: Display the first eight answers for manual grading
    print("\nHuman Evaluation: Grade these eight answers")

    for index in range(8):

        print(f"\nQuestion {index + 1}:")
        print(golden_set[index]["question"])

        print("\nGenerated Answer:")
        print(judge_results[index]["generated_answer"])

        print("\nJudge Accuracy Score:")
        print(judge_results[index]["judge_scores"]["accuracy"]["score"])


# Execute evaluations only when running this script directly
def main(evaluation_results):
    # Test: Generate a grounded answers
    test_question = [
        "I never received the paneer roll I paid for, can I get compensated?",
        "My refund for a missing item hasn't arrived. What is the refund policy?",
        "How long is a Zomato gift card valid?",
        "Can you recommend a good laptop for machine learning?"
        ]

    for q in test_question:
        print(f"\nQuestion: {q}")
        print(f"Answer: {answer(q)}")



    # Threshold evaluation 
    # Loading out-of-scope questions
    with open(PROJECT_ROOT / "data" / "oos_questions.json", encoding="utf-8") as file:
        oos_questions = json.load(file)


    # Calculate dense similarity scores
    golden_scores = []

    for item in golden_set:
        results = dense_retrieve(item["question"], top_k=1)
        golden_scores.append(results[0]["score"] if results else 0)


    oos_scores = []

    for item in oos_questions:
        results = dense_retrieve(item["question"], top_k=1)
        oos_scores.append(results[0]["score"] if results else 0)


    # Sweep across the required thresholds
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    threshold_results = []

    for threshold in thresholds:
        golden_answered = sum(
            score >= threshold for score in golden_scores
        )

        oos_refused = sum(
            score < threshold for score in oos_scores
        )

        golden_share = golden_answered / len(golden_scores)
        oos_refused_share = oos_refused / len(oos_scores)

        combined_score = (golden_answered + oos_refused) / (len(golden_scores) + len(oos_scores))

        threshold_results.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "golden_answered_share": golden_share,
            "oos_refused": oos_refused,
            "oos_refused_share": oos_refused_share,
            "combined_correct_behaviour": combined_score
        })


    # Results: Display threshold comparison
    print("\nThreshold Sweep Results")

    for result in threshold_results:
        print(
            f"Threshold: {result['threshold']:.2f} | "
            f"Golden answered: {result['golden_answered_share']:.4f} | "
            f"OOS refused: {result['oos_refused_share']:.4f} | "
            f"Combined: {result['combined_correct_behaviour']:.4f}"
        )


    # Results: Select the best threshold
    best_result = max(
        threshold_results,
        key=lambda result: (
            result["combined_correct_behaviour"],
            -result["threshold"]
        )
    )

    print("\nSelected threshold:", best_result["threshold"])



    # Evaluation: Generate and judge answers for all 16 golden questions
    judge_results = []

    with open(PROJECT_ROOT / "prompts" / "judge_rubric.txt", encoding="utf-8") as file:
        judge_rubric = file.read()

    for item in golden_set:

        question = item["question"]
        expected_doc_id = item["expected_doc_id"]

        # Generate the assistant's answer
        generated_answer = answer(question)

        # Retrieve the expected policy as the reference answer
        reference_answer = next(
            doc["text"] for doc in documents
            if doc["doc_id"] == expected_doc_id
        )

        # Construct the judge prompt
        judge_prompt = f"""
            {judge_rubric}

            Question:
            {question}

            Reference answer:
            {reference_answer}

            Generated answer:
            {generated_answer}
        """

        messages = [{"role": "user", "content": judge_prompt}]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        # Generate judge scores
        with torch.no_grad():
            outputs = llm.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        judge_response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        # Parse the judge's JSON response
        try:
            json_start = judge_response.find("{")
            json_end = judge_response.rfind("}") + 1

            scores = json.loads(judge_response[json_start:json_end])

            judge_results.append({
                "question": question,
                "expected_doc_id": expected_doc_id,
                "generated_answer": generated_answer,
                "judge_scores": scores
            })

        except (json.JSONDecodeError, ValueError):
            print(f"Invalid judge response for: {question}")
            print(judge_response)


    # Metrics: Calculate mean score for each evaluation dimension
    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety"
    ]

    print("\nJudge Evaluation Results")

    for dimension in dimensions:

        dimension_scores = [
            result["judge_scores"][dimension]["score"]
            for result in judge_results
        ]

        mean_score = sum(dimension_scores) / len(dimension_scores)

        print(f"{dimension.capitalize()}: {mean_score:.2f}/5")


    # Results: Save judge evaluation
    with open(PROJECT_ROOT / "reports" / "partD_judge_results.json", "w", encoding="utf-8") as file:
        json.dump(judge_results, file, indent=4)

    print("\nJudge results saved to reports/partD_judge_results.json")

    # # Evaluation: Inspect individual judge scores
    # print("\nIndividual Judge Scores")

    # for result in judge_results:
    #     scores = result["judge_scores"]

    #     print(f"\nQuestion: {result['question']}")

    #     for dimension in dimensions:
    #         print(f"{dimension}: {scores[dimension]['score']}")


    # Build component-wise failure analysis
    print("\nComponent-wise Failure Analysis")

    failure_results = []

    for index, item in enumerate(golden_set):

        retrieval_hit = (
            evaluation_results[index]["reranked_rank"] is not None
            and evaluation_results[index]["reranked_rank"] <= 3
        )

        threshold_outcome = (
            "Answered" if golden_scores[index] >= 0.25 else "Refused"
        )

        accuracy_score = judge_results[index]["judge_scores"]["accuracy"]["score"]

        failure_results.append({
            "question": item["question"],
            "retrieval_hit_at_3": retrieval_hit,
            "threshold_outcome": threshold_outcome,
            "judge_accuracy": accuracy_score
        })

        print(
            f"{index + 1}. {item['question']} | "
            f"Hit@3: {retrieval_hit} | "
            f"Guardrail: {threshold_outcome} | "
            f"Accuracy: {accuracy_score}"
        )


    # Results: Save component-wise failure analysis
    with open(
        PROJECT_ROOT / "reports" / "partD_failure_analysis.json", "w", encoding="utf-8") as file:
        json.dump(failure_results, file, indent=4)


    # Human evaluation: Display the first eight answers for manual grading
    print("\nHuman Evaluation: Grade these eight answers")

    for index in range(8):

        print(f"\nQuestion {index + 1}:")
        print(golden_set[index]["question"])

        print("\nGenerated Answer:")
        print(judge_results[index]["generated_answer"])

        print("\nJudge Accuracy Score:")
        print(judge_results[index]["judge_scores"]["accuracy"]["score"])


# Execute evaluations only when running this script directly
if __name__ == "__main__":
    load_retrieval_models()
    load_llm()
    evaluation_results = evaluate_retrievers()
    main(evaluation_results)