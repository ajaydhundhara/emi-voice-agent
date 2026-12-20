"""Rewrite a reply sentence into text the local TTS pronounces reliably.

Amounts and dates are written as words, in the language of the sentence: "₹12,500" becomes
"twelve thousand five hundred rupees" in English. Qwen3-TTS has no Hindi training and misread
digits and acronyms in Hindi ("1,634" -> "664"), while Hindi number words and acronyms spelled in
Devanagari were read correctly. This runs on every sentence before synthesis; the transcript and
checks keep the original text.
"""

import re

ONES = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह "
    "उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस "
    "तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस "
    "पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरेपन चौवन पचपन छप्पन सत्तावन "
    "अट्ठावन उनसठ साठ इकसठ बासठ तिरेसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर "
    "बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी "
    "चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे "
    "छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(ONES) == 100

# Terms the model misreads in Latin script.
LEXICON = {
    "EMI": "ईएमआई",
    "crore": "करोड़",
    "lakh": "लाख",
    "hazaar": "हज़ार",
    "hazar": "हज़ार",
    "rupaye": "रुपये",
    "rupees": "रुपये",
}

NUMBER = r"\d+(?:,\d+)*(?:\.\d+)?"
SCALE = r"(?:crore|lakh|करोड़|लाख)"


def hindi_number(n: int) -> str:
    if n < 100:
        return ONES[n]
    parts = []
    for size, word in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        count, n = divmod(n, size)
        if count:
            parts.append(f"{hindi_number(count)} {word}")
    if n:
        parts.append(ONES[n])
    return " ".join(parts)


def number_words(text: str) -> str:
    whole, _, fraction = text.replace(",", "").partition(".")
    n = int(whole)
    if fraction.rstrip("0") == "5":
        return {0: "आधा", 1: "डेढ़", 2: "ढाई"}.get(n, f"साढ़े {hindi_number(n)}")
    if fraction.rstrip("0"):
        return f"{hindi_number(n)} दशमलव " + " ".join(ONES[int(d)] for d in fraction.rstrip("0"))
    return hindi_number(n)


def _replace_terms(text: str, lexicon: dict[str, str]) -> str:
    for term in sorted(lexicon, key=len, reverse=True):
        text = re.sub(rf"(?<![\w]){re.escape(term)}(?![\w])", lexicon[term], text, flags=re.I)
    return text


def is_hindi(text: str) -> bool:
    """The agent writes Hindi only in Devanagari, so the script tells the language."""
    return any("\u0900" <= char <= "\u097f" for char in text)


def pronounce(text: str, lexicon: dict[str, str] | None = None) -> str:
    if lexicon:
        text = _replace_terms(text, lexicon)  # custom names first, so they win over defaults
    return _hindi(text) if is_hindi(text) else _english(text)


def _hindi(text: str) -> str:
    text = re.sub(
        rf"(?:₹|\bRs\.?|\bINR)\s*({NUMBER})(\s*{SCALE})?(?:\s*(?:रुपये|रुपए|rupees))?",
        lambda m: f"{number_words(m[1])}{m[2] or ''} रुपये",
        text,
    )
    text = re.sub(rf"({NUMBER})\s*%", lambda m: f"{number_words(m[1])} प्रतिशत", text)

    # Ordinals ("10th") are read as cardinals; a letter suffix ("99A") is kept as a separate word.
    def number(m: re.Match) -> str:
        followed_by_letter = m.end() < len(m.string) and m.string[m.end()].isalpha()
        return number_words(m[1]) + (" " if followed_by_letter else "")

    text = re.sub(rf"(?<![\d.,])({NUMBER})(?![\d])(?:(?:st|nd|rd|th)(?![A-Za-z]))?", number, text)
    return _replace_terms(text, LEXICON)


EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
EN_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
EN_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
YEAR = r"(?:,?\s+(20\d\d))?"


def english_number(n: int) -> str:
    """Indian scales: 250000 -> "two lakh fifty thousand"."""
    parts = []
    for size, word in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"), (100, "hundred")):
        count, n = divmod(n, size)
        if count:
            parts.append(f"{english_number(count)} {word}")
    if n >= 20:
        ten, one = divmod(n, 10)
        parts.append(EN_TENS[ten - 2] + (f"-{EN_ONES[one]}" if one else ""))
    elif n or not parts:
        parts.append(EN_ONES[n])
    return " ".join(parts)


def english_ordinal(n: int) -> str:
    """24 -> "twenty-fourth"."""
    head, last = re.fullmatch(r"(.*?)([a-z]+)", english_number(n)).groups()
    if last.endswith("y"):
        return f"{head}{last[:-1]}ieth"
    return head + EN_ORDINALS.get(last, last + "th")


def _english(text: str) -> str:
    def words(number: str) -> str:
        whole, _, fraction = number.replace(",", "").partition(".")
        spoken = english_number(int(whole))
        if fraction := fraction.rstrip("0"):
            spoken += " point " + " ".join(EN_ONES[int(d)] for d in fraction)
        return spoken

    def date(day: str, month: str, year: str | None) -> str:
        spoken = f"the {english_ordinal(int(day))} of {month}"
        return f"{spoken} twenty {english_number(int(year[2:]))}" if year else spoken

    text = re.sub(
        rf"(?:₹|\bRs\.?|\bINR)\s*({NUMBER})(\s*(?:crore|lakh))?(?:\s*rupees)?",
        lambda m: f"{words(m[1])}{m[2] or ''} rupees",
        text,
    )
    text = re.sub(
        rf"\b(?:the\s+)?{DAY}\s+(?:of\s+)?({MONTHS})\b{YEAR}",
        lambda m: date(m[1], m[2], m[3]),
        text,
    )
    text = re.sub(rf"\b({MONTHS})\s+{DAY}\b{YEAR}", lambda m: date(m[2], m[1], m[3]), text)
    text = re.sub(rf"({NUMBER})\s*%", lambda m: f"{words(m[1])} percent", text)
    text = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", lambda m: english_ordinal(int(m[1])), text)
    return re.sub(rf"(?<![\w.,])({NUMBER})(?!\w)", lambda m: words(m[1]), text)
