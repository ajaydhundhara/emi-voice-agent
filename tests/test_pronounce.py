import pytest

from voice_agent.pronounce import ONES, hindi_number, number_words, pronounce


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (7, "सात"),
        (75, "पचहत्तर"),
        (100, "एक सौ"),
        (1634, "एक हज़ार छह सौ चौंतीस"),
        (2026, "दो हज़ार छब्बीस"),
        (500000, "पाँच लाख"),
        (31875000, "तीन करोड़ अठारह लाख पचहत्तर हज़ार"),
        (1500000000, "एक सौ पचास करोड़"),
    ],
)
def test_hindi_numbers(n, words):
    assert hindi_number(n) == words


def test_every_number_below_100_has_its_own_word():
    assert len(ONES) == len(set(ONES)) == 100


@pytest.mark.parametrize(
    ("text", "words"),
    [("0.5", "आधा"), ("1.5", "डेढ़"), ("2.5", "ढाई"), ("3.5", "साढ़े तीन"), ("4.50", "साढ़े चार")],
)
def test_halves_use_hindi_forms(text, words):
    assert number_words(text) == words


def test_other_decimals_are_read_digit_by_digit():
    assert number_words("3.18") == "तीन दशमलव एक आठ"


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        # Hindi sentences are the ones with Devanagari in them.
        ("आपकी EMI ₹12,500 है।", "आपकी ईएमआई बारह हज़ार पाँच सौ रुपये है।"),
        ("₹12,500 रुपये की EMI", "बारह हज़ार पाँच सौ रुपये की ईएमआई"),
        ("लोन Rs 3,18,000 है।", "लोन तीन लाख अठारह हज़ार रुपये है।"),
        ("Rs 3.5 करोड़ का लोन", "साढ़े तीन करोड़ रुपये का लोन"),
        ("10% ब्याज", "दस प्रतिशत ब्याज"),
        ("24 दिसंबर को", "चौबीस दिसंबर को"),
        ("Form 99A में", "Form निन्यानवे A में"),
        # English sentences.
        ("Your EMI of ₹12,500 is due.", "Your EMI of twelve thousand five hundred rupees is due."),
        ("It is ₹12,500 rupees.", "It is twelve thousand five hundred rupees."),
        ("A loan of ₹2,50,000.", "A loan of two lakh fifty thousand rupees."),
        ("It is due on 5 January.", "It is due on the fifth of January."),
        ("Due on the 24th of December.", "Due on the twenty-fourth of December."),
        ("On December 31, 2026.", "On the thirty-first of December twenty twenty-six."),
        ("I will note the 20th.", "I will note the twentieth."),
        ("You have paid 8 of 24 EMIs.", "You have paid eight of twenty-four EMIs."),
        ("The rate is 10.5%.", "The rate is ten point five percent."),
        ("AI assistant", "AI assistant"),
    ],
)
def test_sentences_are_rewritten_for_speech(text, spoken):
    assert pronounce(text) == spoken


def test_custom_terms_apply_first_and_match_whole_words_only():
    lexicon = {"Lumen": "ल्यूमेन", "Lumen Finance": "ल्यूमेन फ़ाइनेंस"}
    assert pronounce("Lumen, Lumen Finance से", lexicon) == "ल्यूमेन, ल्यूमेन फ़ाइनेंस से"
    assert pronounce("Lumens", lexicon) == "Lumens"
    assert pronounce("EMIs") == "EMIs"
