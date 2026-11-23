import re


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)        # remove links
    text = re.sub(r'u/\w+', '', text)          # remove reddit usernames
    text = re.sub(r'[^a-z0-9\s!?]', '', text)  # keep letters, numbers, spaces, ! ?
    return text.strip()
