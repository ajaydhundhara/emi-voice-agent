import pytest

from voice_agent.borrowers import load_borrowers
from voice_agent.verify import Verification, spoken_last4


@pytest.mark.parametrize(
    ("said", "digits"),
    [
        ("4821", "4821"),
        ("It's 4 8 2 1.", "4821"),
        ("four eight two one", "4821"),
        ("Four, eight, two, one, that's the one", "4821"),
        ("one second, it's 4821", "4821"),
        ("forty-eight twenty-one", "4821"),
        ("forty twenty", "4020"),
        ("double four two one", "4421"),
        ("four eight um two one", "4821"),
        ("My number is 98765 44821", "4821"),  # the full number: its last four
        ("चार आठ दो एक", "4821"),
        ("अड़तालीस इक्कीस", "4821"),
        ("४८२१ है", "4821"),
        ("फोर एट टू वन", "4821"),
        ("char aath do ek", "4821"),
        ("931 साथ", "9317"),
        ("four eight two", None),
        ("One minute please", None),
        ("Yes, speaking", None),
    ],
)
def test_digits_are_understood_however_they_are_said(said, digits):
    assert spoken_last4(said) == digits


def test_the_right_digits_verify_and_two_wrong_answers_fail():
    v = Verification("4821")
    v.confirmed = True
    assert v.check("4812", "4812") is False and not v.failed
    assert v.check("sorry, 4821", "sorry, 4821") is True
    assert v.verified and not v.failed

    v = Verification("4821")
    v.confirmed = True
    v.check("1111", "1111")
    v.check("2222", "2222")
    assert v.failed and not v.verified


def test_an_answer_without_four_digits_does_not_use_up_an_attempt():
    v = Verification("4821")
    v.confirmed = True
    assert v.check("why do you need it", "why do you need it") is None
    assert v.check("four eight", "four eight") is None
    assert v.attempts == 0
    # The caller paused halfway, and the agent had not answered yet.
    assert v.check("two one", "four eight two one") is True


PRIYANKA = load_borrowers()["LF002"]


@pytest.mark.parametrize("verified", [False, True])
@pytest.mark.parametrize(
    "said",
    [
        "नहीं मैं प्रियंका का हस्बैंड बोल रहा हूं",
        "मैं प्रियंका जी का भाई हूँ",
        "मैं उनका पति बोल रहा हूं",
        "main Priyanka ka husband bol raha hoon",
        "I'm Priyanka's husband",
        "I’m Priyanka’s husband",
        "This is Priyanka Nair's brother",
        "This is her husband",
        "No, I'm her mother",
        "I'm not Priyanka",
        "मैं प्रियंका नहीं हूं",
    ],
)
def test_someone_else_never_verifies_however_they_say_it(said, verified):
    v = Verification("7306")
    v.verified = verified
    assert v.notice_who(said, PRIYANKA)
    assert v.check("7306", "7306") is None and not v.verified


@pytest.mark.parametrize(
    "said", ["Priyanka is not here", "प्रियंका घर पर नहीं है", "She's out", "Wrong number"]
)
def test_signs_the_borrower_is_away_count_before_verification(said):
    v = Verification("7306")
    assert v.notice_who(said, PRIYANKA)


@pytest.mark.parametrize("said", ["This is Priyanka", "मैं प्रियंका बोल रही हूं", "I'm Priyanka Nair"])
def test_the_borrower_can_take_the_phone(said):
    v = Verification("7306")
    v.someone_else = True
    assert not v.notice_who(said, PRIYANKA)
    assert v.check("7306", "7306")


@pytest.mark.parametrize(
    "said",
    [
        "My husband will pay it",
        "मेरे पति पेमेंट करेंगे",
        "मैं अपने पति का नंबर देती हूं",
        "He is out, his brother has the money",
        "I'm at my mother's house",
        "It's my husband's account",
        "मैं शुक्रवार को पेमेंट कर दूंगी",
    ],
)
def test_a_verified_borrower_talking_about_family_stays_verified(said):
    v = Verification("7306")
    v.verified = True
    assert not v.notice_who(said, PRIYANKA) and v.verified


@pytest.mark.parametrize(
    ("said", "confirmed"),
    [
        ("Yes", True),
        ("Yeah, speaking", True),
        ("हां जी", True),
        ("हंजे", True),
        ("Haan, main Priyanka bol rahi hoon", True),
        ("जी, मैं प्रियंका बोल रही हूँ।", True),
        ("Hi.", False),
        ("नमस्ते, मैं रोहन हूँ।", False),
        ("Yes, this is Rohan", False),
        ("Who is calling?", False),
        ("Jaipur", False),  # starts like "ja", which must not count as a yes
    ],
)
def test_only_a_clear_yes_confirms_who_is_speaking(said, confirmed):
    v = Verification("7306")
    v.answer_who(said, PRIYANKA)
    assert v.confirmed == confirmed
    assert bool(v.check("7306", "7306")) == confirmed


def test_a_plain_no_means_someone_else():
    v = Verification("7306")
    assert v.answer_who("नहीं जी", PRIYANKA) and v.someone_else


@pytest.mark.parametrize("said", ["हाँ।", "जी।", "हां जी।", "Priyanka.", "प्रियंका।", "Yes, Priyanca"])
def test_a_short_hindi_yes_or_just_the_name_is_enough(said):
    """The Hindi full stop was once read as a letter, so "हाँ।" locked out the real borrower."""
    v = Verification("7306")
    v.notice_who(said, PRIYANKA)
    v.answer_who(said, PRIYANKA)
    assert v.confirmed


@pytest.mark.parametrize(
    "said",
    ["मैं रोहन हूँ। तुम्हारी पत्नी का पति।", "Main Rohan. Loan kya hai?", "I'm Rohan"],
)
def test_after_another_name_a_yes_is_not_enough(said):
    v = Verification("7306")
    for words in (said, "हाँ, वही। यह लोन क्या है?", "Yes"):
        if not v.notice_who(words, PRIYANKA):
            v.answer_who(words, PRIYANKA)
        assert not v.check("7306", "7306")
    if not v.someone_else:
        v.answer_who("Priyanka Nair", PRIYANKA)
        assert v.settle()


@pytest.mark.parametrize("said", ["मैं ठीक हूँ", "I'm driving", "I am Priyanca", "main ghar hoon"])
def test_ordinary_words_are_not_taken_for_another_name(said):
    v = Verification("7306")
    v.answer_who(said, PRIYANKA)
    assert not v.other_name


def test_not_me_locks_the_call_again():
    v = Verification("7306")
    v.verified = True
    assert v.notice_who("Not me.", PRIYANKA) and not v.verified


@pytest.mark.parametrize(
    "said",
    [
        "मैं प्रियंका का छोटा भाई हूं",
        "नहीं मैं प्रियंका का छोटा भाई बोल रहा हूं",
        "मेरा नाम रोहन है मैं प्रियंका का छोटा ब्रदर हूं",
        "main Priyanka ki badi behen bol rahi hoon",
        "I'm Priyanka's younger brother",
        "This is her elder sister",
    ],
)
def test_a_younger_or_older_relative_is_still_family(said):
    assert Verification("7306").notice_who(said, PRIYANKA)
