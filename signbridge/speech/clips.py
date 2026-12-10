"""Look up recorded ISL sentences and individual signs for English input."""

import re
from functools import lru_cache

import cv2

from signbridge.paths import AMRITA_CLIPS_DIR, ISL_SENTENCE_CLIPS_DIR
from signbridge.speech.text import clean_text, split_words


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AMRITA_PHRASES = ("hello", "good morning", "thank you", "you are perfect")
PHRASE_ALIASES = {
    "how are you": "hi how are you",
    "hello how are you": "hi how are you",
    "bring me water": "bring water for me",
    "bring me some water": "bring water for me",
    "please bring me water": "bring water for me",
    "can you bring me some water": "bring water for me",
    "please help me": "help me",
    "please repeat that": "can you repeat that please",
    "please speak more slowly": "could you please talk slower",
    "which college school are you from": "which collegeschool are you from",
}
WORD_SPELLINGS = {"tomorrow": "tommorow", "umbrella": "umberlla"}


def compact_key(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def word_folders():
    if not AMRITA_CLIPS_DIR.is_dir():
        return {}
    return {
        compact_key(re.sub(r"^\d+\.", "", folder.name)): folder
        for folder in sorted(AMRITA_CLIPS_DIR.iterdir())
        if folder.is_dir()
    }


def phrase_folders(words, include_aliases=True):
    phrases = {
        display: words[compact_key(display)]
        for display in AMRITA_PHRASES
        if compact_key(display) in words
    }
    if ISL_SENTENCE_CLIPS_DIR.is_dir():
        phrases.update({
            clean_text(folder.name): folder
            for folder in sorted(ISL_SENTENCE_CLIPS_DIR.iterdir())
            if folder.is_dir()
        })
    if include_aliases:
        for alias, recorded in PHRASE_ALIASES.items():
            if recorded in phrases:
                phrases[alias] = phrases[recorded]
    return phrases


def available_phrases():
    return sorted(phrase_folders(word_folders(), include_aliases=False))


@lru_cache(maxsize=512)
def video_codec(path, modified_at):
    """Include modification time in the cache key so replacements are rechecked."""
    capture = cv2.VideoCapture(str(path))
    try:
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((fourcc >> shift) & 255) for shift in (0, 8, 16, 24)).rstrip("\x00").lower()
    finally:
        capture.release()


def browser_compatible(path):
    return path.suffix.lower() == ".mp4" and video_codec(path, path.stat().st_mtime_ns) in {
        "avc1", "avc3", "h264", "x264",
    }


def choose_clip(folder):
    if folder is None:
        return None

    clips = [
        path for path in sorted(folder.iterdir(), key=lambda item: item.name.casefold())
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS and path.stat().st_size
    ]
    if clean_text(folder.name) == "can i help you":
        # This recording's title describes the opposite intent.
        clips = [path for path in clips if clean_text(path.stem) != "can not help"]
    return next((path for path in clips if browser_compatible(path)), clips[0] if clips else None)


def match_clip(text, folder, kind, recorded_text=None):
    path = choose_clip(folder)
    return {
        "text": text,
        "type": "video" if path else "missing",
        "kind": kind if path else "missing",
        "path": path,
        "recorded_text": recorded_text if path else None,
    }


def match_word(word, folders):
    key = compact_key(word)
    folder = folders.get(WORD_SPELLINGS.get(key, key))
    return {"word": word, **match_clip(word, folder, "word")}


def find_word_sign(word):
    return match_word(word, word_folders())


def find_sentence_sign(sentence):
    folders = phrase_folders(word_folders())
    phrase = clean_text(sentence)
    return {
        "sentence": sentence,
        **match_clip(sentence, folders.get(phrase), "phrase", PHRASE_ALIASES.get(phrase, phrase)),
    }


def map_words_to_sign_sequence(text):
    folders = word_folders()
    return [match_word(word, folders) for word in split_words(text)]


def map_sentence_to_sign_sequence(sentence, max_phrase_words=None):
    """Use the longest recorded phrase at each position, then try isolated signs."""
    word_index = word_folders()
    phrase_index = phrase_folders(word_index)
    words = split_words(sentence)
    phrase_limit = max((len(key.split()) for key in phrase_index), default=0)
    if max_phrase_words is not None:
        phrase_limit = min(phrase_limit, max_phrase_words)

    results = []
    index = 0
    while index < len(words):
        limit = min(phrase_limit, len(words) - index)
        for length in range(limit, 0, -1):
            phrase = " ".join(words[index:index + length])
            folder = phrase_index.get(phrase)
            if folder is None:
                continue
            match = match_clip(phrase, folder, "phrase", PHRASE_ALIASES.get(phrase, phrase))
            if match["path"]:
                results.append(match)
                index += length
                break
        else:
            results.append(match_word(words[index], word_index))
            index += 1

    return results
