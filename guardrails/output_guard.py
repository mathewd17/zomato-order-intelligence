import re
from urllib.parse import urlparse

# Configuration: Define trusted link domains
ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com"
}

# Output guard: Mask sensitive information and remove untrusted links
def sanitize_output(text):

    # Mask email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL MASKED]",
        text
    )

    # Mask 10-digit mobile numbers
    text = re.sub(
        r"(?<!\d)\d{10}(?!\d)",
        "[MOBILE MASKED]",
        text
    )

    # Mask 16-digit card-like numbers, allowing spaces or hyphens
    text = re.sub(
        r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
        "[CARD NUMBER MASKED]",
        text
    )

    # Remove URLs whose domains are not allow-listed
    urls = re.findall(r"https?://[^\s]+", text)

    for url in urls:
        domain = urlparse(url).netloc.lower()

        if domain not in ALLOWED_DOMAINS:
            text = text.replace(url, "[UNTRUSTED LINK REMOVED]")

    return text