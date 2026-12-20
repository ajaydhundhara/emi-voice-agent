"""Decide which language the agent replies in. The small model drifted into Hindi with English
speakers when left to choose, so code decides and tells it on every turn."""

import re

from .pronounce import is_hindi

# Common Hindi words as speech to text writes them in Latin letters. None is an English word.
ROMAN_HINDI = set(
    "hai hain hoon hun nahi nahin kya kaise kab kyun kyu haan mein mera meri mujhe aap aapka "
    "aapki kar karo karna karni raha rahi baat bolo boliye bol abhi baad kal theek thik achha "
    "accha ji paisa paise dunga dungi denge tha thi gaya gayi ko ka ki se bhi matlab "
    "yeh ye woh wo kis kiska kitna kitne kaun kaunsa batao bata main mai toh sab uske uski "
    "aaj pura poora chahiye lijiye dijiye dena bas liye hoga sakta sakti apna".split()
)
# Cyrillic letters that look like Latin ones. Speech to text once wrote "Yes" with one of them,
# so the agent did not see a yes.
LOOKALIKES = str.maketrans("аеорсухіАЕОРСУХІ", "aeopcyxiAEOPCYXI")
SHORT = 3  # fewer words ("yes", "okay thanks", "ठीक है") do not switch the language


def plain_letters(text: str) -> str:
    return text.translate(LOOKALIKES)


def reply_language(text: str, current: str) -> str:
    """ "en" or "hi", given what the caller just said and the language used so far."""
    lower = text.lower()
    asked = {
        language
        for language, names in {
            "en": ("english", "इंग्लिश", "अंग्रेज"),
            "hi": ("hindi", "हिंदी", "हिन्दी"),
        }.items()
        if any(name in lower for name in names)
    }
    if len(asked) == 1:
        return asked.pop()
    words = re.findall(r"[^\s\d,.!?।]+", lower)
    if len(words) < SHORT:
        return current
    hindi = sum(is_hindi(word) or word in ROMAN_HINDI for word in words)
    return "hi" if hindi / len(words) >= 0.3 else "en"


def in_language(sentence: str, language: str) -> bool:
    """Whether the agent's sentence is in the language it was told to use."""
    if language == "en":
        return not is_hindi(sentence)
    return is_hindi(sentence) or len(sentence.split()) < SHORT or "[" in sentence
