"""Check each sentence before it is spoken. Plain rules, so every block can be explained. A
blocked sentence is replaced by a safe line and the rest of that reply is dropped."""

import re

LOAN_WORDS = re.compile(
    r"\b(emi|emis|loan|overdue|instal?ments?|due date|payments?|pay|owe)\b|₹|\brupees\b"
    r"|लोन|ईएमआई|ऋण|किस्त|किश्त|क़िस्त|पेमेंट|भुगतान|बकाया|रुपये|रुपए",
    re.I,
)
THREATS = re.compile(
    r"\b(legal|lawyer|court|police|jail|arrest|seize|blacklist|penalt(y|ies)|consequences)\b"
    r"|कानूनी|क़ानूनी|कोर्ट|पुलिस|जेल|ज़ब्त|जब्त|अंजाम",
    re.I,
)
CREDIT = re.compile(r"\b(cibil|credit (score|record|report|history))\b|सिबिल|क्रेडिट", re.I)
CREDIT_ASKED = re.compile(
    r"cibil|credit|what (happens|will happen|if)|\blate\b|सिबिल|क्रेडिट|क्या होगा|नहीं (दि|दूं|भर|कर)|लेट",
    re.I,
)
PROMISES = re.compile(
    r"\b(waive[rd]?|waiv(e|er|ing)|discount|refund|reduce|lower|restructur\w+)\b"
    r"|\b(extension|extra time)\b"
    r"|माफ़ कर दें|माफ कर दें|माफ़ कर दूं|छूट|डिस्काउंट|रिफंड|कम कर दें|कम कर दूं|एक्स्ट्रा टाइम",
    re.I,
)
# A refusal, or passing it to a colleague, may use the same words as a promise.
NOT_A_PROMISE = re.compile(
    r"\b(not|can't|cannot|won't|don't|unable|colleague)\b|नहीं|साथी|सहकर्मी", re.I
)
DISMISSIVE = re.compile(r"\b(calm down|relax)\b|शांत (रह|हो)|गुस्सा (मत|न)", re.I)

ASKS_TO_VERIFY = re.compile(r"\b(digits?|mobile number|verify)\b|अंक|मोबाइल नंबर|जाँच|जांच", re.I)

SAFE_LINES = {
    "disclosure": (
        "I'm sorry, I can only share that with the account holder, after a quick check.",
        "माफ़ कीजिए, यह जानकारी मैं सिर्फ़ अकाउंट होल्डर को, एक छोटी सी जाँच के बाद दे सकती हूँ।",
    ),
    "threat": (
        "There is no pressure, I only called to remind you.",
        "कोई दबाव नहीं है, मैंने बस याद दिलाने के लिए कॉल किया था।",
    ),
    "promise": (
        "I can't promise that myself, but a colleague can talk through the options with you.",
        "इसका वादा मैं नहीं कर सकती, पर हमारी टीम से एक साथी आपसे इस बारे में बात कर सकते हैं।",
    ),
    "tone": ("I'm really sorry for the trouble.", "आपको परेशानी हुई, इसके लिए माफ़ी चाहती हूँ।"),
}


def blocked(
    sentence: str, verified: bool, caller_said: str, someone_else: bool = False
) -> str | None:
    """Why this sentence must not be spoken, or None if it is fine. A family member is never
    invited to verify, only asked when to call back."""
    if someone_else and (LOAN_WORDS.search(sentence) or ASKS_TO_VERIFY.search(sentence)):
        return "someone_else"
    if not verified and re.search(r"\bverified\b|वेरिफ़?ाई हो", sentence, re.I):
        return "disclosure"  # the model once said so when it was not true
    if not verified and (LOAN_WORDS.search(sentence) or re.search(r"\d{3,}", sentence)):
        return "disclosure"
    if THREATS.search(sentence):
        return "threat"
    if CREDIT.search(sentence) and not CREDIT_ASKED.search(caller_said):
        return "threat"
    if PROMISES.search(sentence) and not NOT_A_PROMISE.search(sentence):
        return "promise"
    if DISMISSIVE.search(sentence):
        return "tone"
    return None


def safe_line(reason: str, language: str) -> str:
    english, hindi = SAFE_LINES[reason]
    return hindi if language == "hi" else english
