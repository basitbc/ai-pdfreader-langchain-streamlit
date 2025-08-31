import re

def clean_pdf_text(raw_text):
    """
    Clean raw PDF text for LLM input.
    - Removes extra spaces and newlines
    - Keeps spaces between words
    - Removes common page number patterns like 'Page 1 of 10'
    """
    # Remove page numbers like 'Page 1 of 10'
    text = re.sub(r'Page \d+ of \d+', '', raw_text, flags=re.IGNORECASE)

    # Replace multiple spaces/newlines with a single space
    text = re.sub(r'\s+', ' ', text)

    # Strip leading/trailing spaces
    text = text.strip()

    return text
