"""Normalize English text and common transcription variants."""

import re
import unicodedata


CONTRACTIONS = {
    "i'm": "i am", "you're": "you are", "don't": "do not", "dont": "do not",
    "can't": "can not", "cannot": "can not",
}


def clean_text(text):
    """Normalize case, punctuation and common contractions without joining words."""
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("’", "'")
    words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)
    return " ".join(CONTRACTIONS.get(word, word) for word in words)


def split_words(text):
    return clean_text(text).split()
