"""Work out the payment date behind "Friday", "in four days" or "the 25th". The small model got
these wrong ("next Friday" became "Friday of next month"), so code does it and the agent reads
the date back."""

import re
from datetime import date, timedelta

from .verify import WORDS

# How English and Hindi day names are said and written by speech to text.
WEEKDAYS = [
    "monday|mon|सोमवार|मंडे|somvar|somwar",
    "tuesday|मंगलवार|ट्यूजडे|ट्यूज़डे|mangalvar|mangalwar",
    "wednesday|बुधवार|वेडनेसडे|वेडनसडे|budhvar|budhwar",
    "thursday|गुरुवार|थर्सडे|guruvar|guruwar",
    "friday|शुक्रवार|फ्राइडे|फ़्राइडे|shukravar|shukrawar",
    "saturday|शनिवार|सैटरडे|shanivar|shaniwar",
    "sunday|रविवार|इतवार|संडे|ravivar|raviwar",
]
TOMORROW = {"tomorrow", "कल", "kal", "टुमॉरो"}
DAYS = {"days", "day", "दिन", "din"}
PAST = {"ago", "पहले", "pehle", "yesterday", "last", "दिया", "चुका", "चुकी", "diya", "chuka"}
PAST |= {"था", "थी", "गया", "गई", "tha", "thi", "gaya"}
# "चुका दूंगा" is "I will pay", though "चुका" alone is "paid".
WILL = re.compile(r"(चुका|चुकी|दिया|chuka) (?=दूं|दूँ|दें|सक|पाऊ|पाउ|dung|denge|sak)")
TODAY = {"today", "tonight", "आज", "aaj"}
DAY_OF_MONTH = {"तारीख", "तारीख़", "tarikh"}


def payment_date(text: str, today: date) -> date | None:
    """The coming day the caller named, or None. "कल" can also mean yesterday, so a sentence
    about the past gives None."""
    words = [w for w in re.split(r"[\s,.!?।]+", WILL.sub("", text.lower())) if w]
    if PAST & set(words):
        return None
    for i, word in enumerate(words):
        before = words[max(0, i - 2) : i]
        if word in {"परसों", "parson"} or "day after tomorrow" in text.lower():
            return today + timedelta(days=2)
        if word in TOMORROW:
            return today + timedelta(days=1)
        for weekday, names in enumerate(WEEKDAYS):
            if word in names.split("|"):
                return today + timedelta(days=(weekday - today.weekday()) % 7 or 7)
        # "four more days", "चार दिन"
        if word in DAYS and (count := _last_number(before)):
            return today + timedelta(days=count)
        # "25 तारीख", "the 25th", "25 December"
        day = _last_number(before) if word in DAY_OF_MONTH else None
        if match := re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)", word):
            day = int(match[1])
        if day:
            return _coming(day, today)
    return today if TODAY & set(words) else None  # last, for "not today, on Friday"


def _last_number(words: list[str]) -> int | None:
    for word in reversed(words):
        number = word if word.isdecimal() else WORDS.get(word, "")
        if number and 0 < int(number) <= 31:
            return int(number)
    return None


def _coming(day: int, today: date) -> date | None:
    """The next time the calendar shows this day of the month."""
    for ahead in range(62):
        candidate = today + timedelta(days=ahead)
        if candidate.day == day:
            return candidate
    return None


HOURS = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
CALL_TIME = re.compile(
    rf"\b(at|after|by|around|till|until) {HOURS}\b|\b{HOURS} ?(am|pm|a\.m|p\.m|o'clock)\b"
    r"|\b(tomorrow|tonight|morning|afternoon|evening|night|noon)\b"
    r"|\bnext (week|month)\b|\bafter (work|lunch)\b"
    r"|\b(after|in) (an?|\w+) (hour|day|week|month)s?\b"
    r"|बजे|(?<!\S)(कल|शाम|सुबह|रात|दोपहर|परसों)(?!\S)|(घंटे|दिन|हफ्ते|हफ़्ते|महीने) (के )?बाद"
    rf"|(?<!\S)({'|'.join(WEEKDAYS)})(?!\S)",
    re.I,
)
NOT_THEN = re.compile(r"\b(not|won't|can't|cannot|don't|isn't)\b|नहीं|(?<!\S)मत(?!\S)", re.I)


def gave_call_time(text: str) -> bool:
    """Whether the caller said when to call back. "Not back for at least two months" is not a
    time: in a live call "at least" was taken for one, and the agent hung up."""
    text = re.sub(r"^\s*(no|नहीं)[\s,.।]+", "", text.lower())  # "No, call her at six"
    return bool(CALL_TIME.search(text)) and not NOT_THEN.search(text)
