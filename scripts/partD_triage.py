import pandas as pd
import numpy as np

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
import json

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# Load tickets
tickets = pd.read_csv("data/tickets.csv")

# Evaluation sample 
evaluation_tickets = tickets.sample(100, random_state=42)

# Number of evaluation tickets per category
print(evaluation_tickets["category"].value_counts())

# Unique evaluation texts
evaluation_texts = set(evaluation_tickets["text"])

print("\nUnique evaluation texts:", len(evaluation_texts))


# Find examples that are not present in the evaluation sample
for category in sorted(tickets["category"].unique()):

    # Get unique ticket texts belonging to this category
    category_tickets = tickets[tickets["category"] == category]
    unique_texts = category_tickets["text"].drop_duplicates()

    # Exclude all evaluation ticket texts
    unused_texts = unique_texts[
        ~unique_texts.isin(evaluation_texts)
    ]

    # Verify the minimum requirement from the brief
    assert len(unused_texts) >= 11, (
        f"Not enough unused examples for {category}"
    )

print("\nUnused example requirement verified.")



# Model from Hugging Face 
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

print("\nLoading tokenizer...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")

# Load the model on CPU 
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

model.to("cpu")
model.eval()

print("Model loaded successfully!")



# Function for ticket classification
def classify_ticket(text, prompt):
    # Insert the ticket into the selected prompt template
    formatted_prompt = prompt.replace("{ticket_text}", text)

    # Prepare the chat message
    messages = [
        {"role": "user", "content": formatted_prompt}
    ]

    # Convert the message into model inputs
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    # Generate output using greedy decoding
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=80,
            pad_token_id=tokenizer.eos_token_id
        )

    # Extract only newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    # Remove Markdown code fences if the model includes them
    response = response.strip()

    if response.startswith("```"):
        response_lines = response.splitlines()

        # Remove the opening and closing code-fence lines
        response = "\n".join(response_lines[1:-1])

    # Parse and validate the JSON response
    try:
        result = json.loads(response)

        allowed_labels = {
            "refund",
            "wrong_item",
            "payment_failure",
            "account",
            "delivery_delay",
            "food_quality"
        }

        category = result.get("category")

        if category not in allowed_labels:
            return None

        return category

    except (json.JSONDecodeError, AttributeError):
        return None

# Evaluation function
def evaluate_prompt(prompt, evaluation_data, prompt_name):

    # Store actual and predicted categories
    y_true = []
    y_pred = []

    # Count invalid model responses
    invalid_count = 0

    # Classify every evaluation ticket
    for _, row in evaluation_data.iterrows():

        actual = row["category"]
        predicted = classify_ticket(row["text"], prompt)

        y_true.append(actual)

        # Count invalid responses separately
        if predicted is None:
            invalid_count += 1
            y_pred.append("invalid")
        else:
            y_pred.append(predicted)

    # Define the six valid categories
    labels = [
        "refund",
        "wrong_item",
        "payment_failure",
        "account",
        "delivery_delay",
        "food_quality"
    ]

    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Calculate precision and recall for each category
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
        average= None
    )

    # Calculate confusion matrix
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    # Calculate invalid-output rate
    invalid_rate = invalid_count / len(evaluation_data)

    # Display results
    print(f"\n{'=' * 50}")
    print(f"Results: {prompt_name}")
    print(f"{'=' * 50}")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Invalid outputs: {invalid_count}")
    print(f"Invalid-output rate: {invalid_rate:.2%}")

    print("\nPer-class metrics:")

    for i, label in enumerate(labels):
        print(
            f"{label}: "
            f"Precision={precision[i]:.4f}, "
            f"Recall={recall[i]:.4f}"
        )

    print("\nConfusion matrix:")
    print(matrix)

    return {
        "accuracy": accuracy,
        "invalid_rate": invalid_rate,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": matrix
    }



# Load both prompt templates
zero_shot_prompt = Path("prompts/triage_zero_shot.txt").read_text(encoding="utf-8")

few_shot_prompt = Path("prompts/triage_few_shot.txt").read_text(encoding="utf-8")


print(f"\nEvaluation sample size: {len(evaluation_tickets)}")


# Define the six examples used in the few-shot prompt
few_shot_examples = {
    "account": "want to delete my account please help",
    "delivery_delay": "food arrived after an hour this is the third time",
    "food_quality": "biryani tasted bad and smelled off please help",
    "payment_failure": "money was deducted but order failed this is the third time",
    "refund": "how do I get a refund for cancelled order very disappointed",
    "wrong_item": "received a different dish"
}

# Verify none of the examples appears in evaluation data
for category, example_text in few_shot_examples.items():
    assert example_text not in evaluation_texts, (
        f"Few-shot example overlaps with evaluation data: {category}"
    )

print("Few-shot examples are text-disjoint from evaluation data.")


# Evaluation: Compare zero-shot and few-shot prompts on the same 100 tickets
zero_shot_results = evaluate_prompt(
    zero_shot_prompt,
    evaluation_tickets,
    "Zero-shot"
)

few_shot_results = evaluate_prompt(
    few_shot_prompt,
    evaluation_tickets,
    "Few-shot"
)


# Results: Save complete zero-shot and few-shot evaluation metrics
results = {
    "zero_shot": {
        "accuracy": zero_shot_results["accuracy"],
        "invalid_rate": zero_shot_results["invalid_rate"],
        "precision": zero_shot_results["precision"].tolist(),
        "recall": zero_shot_results["recall"].tolist(),
        "confusion_matrix": zero_shot_results["confusion_matrix"].tolist()
    },
    "few_shot": {
        "accuracy": few_shot_results["accuracy"],
        "invalid_rate": few_shot_results["invalid_rate"],
        "precision": few_shot_results["precision"].tolist(),
        "recall": few_shot_results["recall"].tolist(),
        "confusion_matrix": few_shot_results["confusion_matrix"].tolist()
    }
}

with open("reports/partD_triage_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nComplete evaluation results saved.")