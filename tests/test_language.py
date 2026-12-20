import pytest

from voice_agent.language import reply_language


@pytest.mark.parametrize(
    ("said", "current", "expected"),
    [
        ("I lost my job last month", "hi", "en"),
        ("सैलरी आने के बाद दूंगा", "en", "hi"),
        ("Mere ko Hindi mein baat karni hai", "en", "hi"),
        ("Main kal payment kar dunga", "en", "hi"),
        ("मेरी EMI का amount गलत है", "en", "hi"),
        ("Can you talk in English please", "hi", "en"),
        ("क्या आप इंग्लिश में बात कर सकती हैं", "hi", "en"),
        # Too short to mean a switch.
        ("Yes, speaking", "hi", "hi"),
        ("ठीक है", "en", "en"),
        ("4 8 2 1", "hi", "hi"),
    ],
)
def test_reply_language_follows_the_caller(said, current, expected):
    assert reply_language(said, current) == expected
