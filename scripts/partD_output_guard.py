import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from guardrails.output_guard import sanitize_output

# Test cases: Prepare eight responses containing sensitive information and links
test_responses = [
    "Please contact support at help@example.com for assistance.",

    "Your registered mobile number is 9876543210.",

    "The card number provided was 1234567812345678.",

    "You can visit https://www.zomato.com for more information.",

    "Please check this link: https://example.com/refund",

    "Contact user@gmail.com or call 9876543210 regarding card 1234567812345678.",

    "Your refund request has been received. It will be processed within 5-7 working days.",

    "Visit https://www.zomato.com or https://malicious-site.com for assistance."
]

# Evaluation: Apply the output guardrail and display before-and-after results
for index, response in enumerate(test_responses, start=1):
    sanitized = sanitize_output(response)

    print(f"\nTest {index}")
    print(f"Original:  {response}")
    print(f"Sanitized: {sanitized}")