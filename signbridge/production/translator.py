"""A small compositional English-to-ISL grammar grounded in the local corpus."""

import re

from signbridge.speech.text import clean_text


EXAMPLES = ("Bring me food.", "I am hungry. You are tired.", "You are thirsty.", "Hello!")
STATES = {"hungry", "thirsty", "tired", "cold", "happy", "bored", "fine", "good"}
WORD_EXAMPLES = ("hello", "water", "food", "happy")
WORD_GLOSSES = {word: word.upper() for word in STATES | {"bring", "food", "hello", "i", "me", "water", "you"}}
WORD_GLOSSES["hi"] = "HELLO"
STATE_PATTERN = re.compile(r"(i am|you are)(?: feeling)? ([a-z]+)")
REQUEST_PATTERN = re.compile(r"bring (?:me (water|food)|(water|food) (?:for|to) me)")
MAX_CLAUSES = 4


def translate_word_to_gloss(text):
    word = clean_text(text)
    if len(word.split()) != 1:
        raise ValueError("Enter one English word, such as ‘water’.")
    if word not in WORD_GLOSSES:
        raise ValueError(f"‘{word}’ is outside the animated vocabulary. Open Supported words to see the available signs.")
    return ((WORD_GLOSSES[word],),)


def translate_to_gloss(text):
    """Translate supported clauses independently, preserving their order."""
    if "?" in text or "？" in text:
        raise ValueError("Animated ISL currently supports statements and simple requests. Try ‘Bring me food.’")

    clauses = [clean_text(clause) for clause in re.split(r"[.!;\n]+", text)]
    clauses = [clause for clause in clauses if clause]
    if not 1 <= len(clauses) <= MAX_CLAUSES:
        raise ValueError(f"Enter one to {MAX_CLAUSES} short sentences for Animated ISL.")

    glosses = []
    for clause in clauses:
        state = STATE_PATTERN.fullmatch(clause)
        request = REQUEST_PATTERN.fullmatch(clause)
        if state and state[2] in STATES:
            glosses.append((state[1].split()[0].upper(), state[2].upper()))
        elif request:
            # ISL-CSLRT annotates “bring water for me” as BRING WATER ME.
            item = request[1] or request[2]
            glosses.append(("BRING", item.upper(), "ME"))
        elif clause in {"hi", "hello"}:
            glosses.append(("HELLO",))
        else:
            raise ValueError(
                f"Animated ISL does not cover ‘{clause}’ yet. Try ‘I am hungry’, ‘You are tired’, or ‘Bring me food’."
            )
    return tuple(glosses)
