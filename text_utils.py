import re


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)       
    text = re.sub(r'u/\w+', '', text)          
    text = re.sub(r'[^a-z0-9\s!?]', '', text) 
    return text.strip()
