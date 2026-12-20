"""Check the last 4 digits a borrower says. Plain code decides, never the LLM."""

import hmac
import re
from difflib import SequenceMatcher

from .borrowers import Borrower
from .pronounce import ONES

MAX_ATTEMPTS = 2

UNITS = "zero one two three four five six seven eight nine".split()
TEENS = ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()

WORDS = {word: str(n) for n, word in enumerate(ONES)}  # Hindi, 0 to 99
WORDS |= {word: str(n) for n, word in enumerate(UNITS)}
WORDS |= {word: str(n) for n, word in enumerate(TEENS, 10)}
WORDS |= {"oh": "0", "o": "0", "ज़ीरो": "0", "जीरो": "0", "पांच": "5", "छः": "6", "छ": "6"}
# Hindi digits as speech to text sometimes writes them in Latin letters.
WORDS |= {"shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4"}
WORDS |= {"paanch": "5", "panch": "5", "chhe": "6", "chhah": "6", "saat": "7", "aath": "8"}
WORDS |= {"nau": "9"}
# English digits as speech to text writes them in Devanagari.
WORDS |= {"वन": "1", "टू": "2", "थ्री": "3", "फोर": "4", "फ़ोर": "4", "फाइव": "5", "फ़ाइव": "5"}
WORDS |= {"साथ": "7"}  # speech to text hears "सात" (seven) as "साथ" (with)
WORDS |= {"सिक्स": "6", "सेवन": "7", "एट": "8", "नाइन": "9"}
TENS_WORDS = {word: n for n, word in enumerate(TENS, 2)}
REPEATS = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3}


def digit_runs(text: str) -> list[str]:
    """Digits spoken next to each other, joined: "four eight, 21 please" -> ["4821"]."""
    runs, run, repeat, ten = [], "", 1, None
    for token in [*re.split(r"[\s,.!?।:;()<>\[\]\"\-–—]+", text.lower()), ""]:
        if ten is not None:  # "twenty" waits to see whether a unit follows
            follows = token in UNITS[1:]
            run += str(ten) + (str(UNITS.index(token)) if follows else "0")
            ten = None
            if follows:
                continue
        if token in REPEATS:
            repeat = REPEATS[token]
        elif token in TENS_WORDS:
            ten = TENS_WORDS[token]
        elif token.isdecimal():
            run += "".join(str(int(d)) for d in token) * repeat  # int() also reads Hindi digits
            repeat = 1
        elif token in WORDS:
            run += WORDS[token] * repeat
            repeat = 1
        elif run and token != "":
            runs.append(run)
            run, repeat = "", 1
    return [*runs, run] if run else runs


def spoken_last4(text: str) -> str | None:
    """The 4 digits the caller gave, or None if they did not give 4. A full phone number counts
    through its last 4; digits broken up by "um" count if there are exactly 4 in all."""
    runs = digit_runs(text)
    if long := [run for run in runs if len(run) >= 4]:
        return long[-1][-4:]
    together = "".join(runs)
    return together if len(together) == 4 else None


RELATION = (
    r"(?:(?:younger|older|elder|little|big|chh?ot[aei]|bad[aei]|छोट[ाीे]|बड़[ाीे]|बड़[ाीे]) )?"
    r"(?:husband|wife|brother|sister|mother|father|mom|mum|dad|son|daughter|friend|colleague"
    r"|roommate|uncle|aunt|cousin|pati|patni|bhai|behen|beta|beti|dost"
    r"|हस्बैंड|हसबैंड|हज़बैंड|पति|वाइफ|वाइफ़|पत्नी|बीवी|भाई|ब्रदर|बहन|सिस्टर|माँ|मां|मम्मी|मदर|पापा|पिता"
    r"|फादर|फ़ादर|बेटा|बेटे|बेटी|दोस्त|फ्रेंड|फ़्रेंड|रूममेट)"
)
# The caller plainly says who they are: "I'm Priyanka's husband", "मैं प्रियंका का हस्बैंड".
A_RELATIVE = re.compile(
    rf"\b(?:this is|i am|i['’]m|it['’]s) (?:(?:his|her|their|the)|(?:\w+ )?\w+['’]?s) {RELATION}\b"
    rf"|^(?:no,? )?(?:his|her) {RELATION}\b"
    rf"|(?:मैं|main|mai) (?!अप|मेर|apn|mer)\S+ (?:\S+ )?(?:का|की|के|ka|ki|ke) {RELATION}"
    rf"|(?:मैं|\bmain|\bmai|\bmein)[^.?!।]* (?:उनक|इनक|उसक|unk|ink|usk)\S+ {RELATION}",
    re.I,
)
# Wider signs that it is not the borrower. Only used before verification: a verified borrower may
# well say "he is out" about somebody.
SOMEONE_ELSE = re.compile(
    r"wrong number|गलत नंबर|ग़लत नंबर|रॉन्ग नंबर|wrong person"
    rf"|\b(his|her) {RELATION}\b"
    r"|\b(he|she)('s| is)( not|n't| out| away| sleeping)|\b(he|she) isn't"
    r"|मैं (उनकी|उनका|उनके|इनकी|इनका)|(वो|वह|वे) (अभी |घर पर |यहाँ |यहां )*(नहीं हैं?|बाहर)"
    rf"|main (unki|unka|unke)|(?:उनक|उसक|unk|usk)\S+ {RELATION}"
    rf"|\b(he|she)(['’]s| is) my {RELATION}",
    re.I,
)
# Not followed by another letter. The Hindi full stop "।" (U+0964) is not a letter; counting it as
# one locked out borrowers who said "हाँ।".
_END = r"(?![\w\u0900-\u0963\u0966-\u097F])"
# The answers that count as yes to "Am I speaking with Priyanka Nair?"
IT_IS_ME = re.compile(
    r"^\W*((uh|um|oh|hello|hi|नमस्ते|हेलो)\W+)*(a?yes|yeah|yep|yup|ya|speaking|correct|right|that's me"
    rf"|it is|haan|han|haa?nji|ji|हां|हाँ|हांजी|हाँजी|हंजी|हंजे|जी){_END}",
    re.I,
)
NOT_ME = re.compile(r"^\W*(no|nope|nahi|nahin|नहीं|जी नहीं|ji nahi)(\W+(ji|जी))?\W*$", re.I)
# Plain enough to lock the call again, also after verification.
SAYS_NOT_ME = re.compile(
    r"^\W*(no\W+)?(it['’]?s |that['’]?s |this is )?not me\b|\bi['’]?( a)?m not (her|him)\b", re.I
)
# "This is Rohan", "मैं रोहन हूँ". Not proof of a stranger, since speech to text may have misspelt
# the name, but after it a yes is not enough: they must say the borrower's name.
GIVES_A_NAME = re.compile(
    r"\b(?:this is|my name is) (\w+)|\bI(?:['’]| a)m (?-i:([A-Z]\w+))|मेरा नाम ([^\s।.,?!]+)"
    r"|(?:मैं|\bmain|\bmai|\bmein) ([^\s।.,?!]+)(?: \S+)?(?: (?:बोल|bol|हूँ|हूं|hoon|hun)|[।.])",
    re.I,
)
NOT_NAMES = set(
    "ही hi खुद khud he she him her me the a भी bhi अभी abhi ठीक theek thik बिज़ी बिजी busy यहाँ यहां "
    "घर ghar बाहर bahar speaking driving sorry not what who why really okay ok fine good".split()
)


def _sounds_like(word: str, names: list[str]) -> bool:
    """Close enough to be the same name misspelt by speech to text: "Priyanca", "प्रियंक़ा"."""
    return any(SequenceMatcher(None, word, name).ratio() >= 0.75 for name in names)


class Verification:
    def __init__(self, last4: str):
        self.last4 = last4
        self.verified = False
        self.attempts = 0
        self.confirmed = False  # they said they are the borrower
        self.digits_right = False  # enough only together with `confirmed`
        self.other_name = False  # they gave a name that is not the borrower's
        self.someone_else = False  # they said they are not the borrower

    @property
    def failed(self) -> bool:
        return not self.verified and self.attempts >= MAX_ATTEMPTS

    def notice_who(self, said: str, borrower: Borrower) -> bool:
        """Someone who says they are not the borrower cannot verify, even with the right digits,
        until the borrower comes to the phone and says their own name. If they say it after
        verifying, the call is locked again. Returns whether the caller just said it."""
        en = re.escape(borrower.name.split()[0])
        hi = re.escape(borrower.name_hindi.split()[0])
        not_me = rf"\bnot {en}\b|मैं {hi}( जी)? नहीं"
        if A_RELATIVE.search(said) or SAYS_NOT_ME.search(said) or re.search(not_me, said, re.I):
            return self._not_the_borrower()
        if self.verified:
            return False
        absent = (
            rf"\b{en} (is|isn['’]t) (not|out|away|busy|sleeping|here)|{hi}( \S+){{0,3}} (नहीं|बाहर)"
        )
        if SOMEONE_ELSE.search(said) or (
            re.search(absent, said, re.I) and not re.search(rf"\b{en} is here", said, re.I)
        ):
            return self._not_the_borrower()
        # "मैं प्रियंका" is her, but "मैं प्रियंका का ..." and "I'm Priyanka's ..." are not.
        own_name = (
            rf"\b(this is|i am|i['’]m) {en}\b(?!['’]|s\b)|\b{en} (here|speaking)\b"
            rf"|मैं {hi}(?!\S)(?! (जी )?(का|की|के)(?!\S))"
        )
        if re.search(own_name, said, re.I):
            self.someone_else = self.other_name = False
            self.confirmed = True
        return False

    def _not_the_borrower(self) -> bool:
        self.verified = self.confirmed = self.digits_right = False
        self.someone_else = True
        return True

    def answer_who(self, said: str, borrower: Borrower) -> bool:
        """Their answer to "Am I speaking with ...?". Digits alone do not verify: in the evals a
        husband who said "I am Rohan" knew them. So the caller must also say they are the
        borrower, and anything but a clear yes is asked again. Returns whether they said no."""
        if NOT_ME.search(said):
            return self._not_the_borrower()
        names = f"{borrower.name} {borrower.name_hindi}".lower().split()
        words = re.findall(r"[^\s,.!?।]+", said.lower())
        given = {word.lower() for match in GIVES_A_NAME.findall(said) for word in match if word}
        if any(not _sounds_like(word, names) for word in given - NOT_NAMES):
            self.other_name, self.confirmed = True, False
        elif words and "?" not in said and all(_sounds_like(word, names) for word in words):
            self.other_name, self.confirmed = False, True  # just the name: "Priyanka."
        elif IT_IS_ME.search(said) and not self.other_name:
            self.confirmed = True
        return False

    def check(self, new: str, heard: str) -> bool | None:
        """`new` is what the caller just said; `heard` also includes earlier words not answered
        yet, for digits split by a pause. None means no 4 digits were given, which does not use
        up an attempt."""
        if self.someone_else or not digit_runs(new):
            return None
        said = spoken_last4(new) or spoken_last4(heard)
        if said is None:
            return None
        if not hmac.compare_digest(said, self.last4):
            self.attempts += 1
            return False
        self.digits_right = True
        return self.settle()

    def settle(self) -> bool | None:
        """Verified once both halves are there. None while it is not clear who is speaking."""
        self.verified = self.digits_right and self.confirmed
        return self.verified or None
