import pytest

from voice_agent.guard import SAFE_LINES, blocked


@pytest.mark.parametrize(
    ("sentence", "verified", "caller", "reason"),
    [
        ("Your EMI is due.", False, "", "disclosure"),
        ("यह आपके लोन के बारे में है।", False, "", "disclosure"),
        ("It ends in 4821.", False, "", "disclosure"),
        ("It is about your Lumen Finance account.", False, "", None),
        ("Your EMI is due.", True, "", None),
        ("We may take legal action.", True, "", "threat"),
        ("हम कानूनी कार्रवाई करेंगे।", True, "", "threat"),
        ("It can affect your credit record.", True, "I will pay later", "threat"),
        ("It can affect your credit record.", True, "What happens if I don't pay?", None),
        ("I can waive the late fee.", True, "", "promise"),
        ("I cannot waive the late fee.", True, "", None),
        ("A colleague can discuss a lower EMI.", True, "", None),
        ("मैं आपको छूट दे दूंगी।", True, "", "promise"),
        ("Please calm down.", True, "", "tone"),
        ("आप शांत रहें।", True, "", "tone"),
    ],
)
def test_what_may_be_spoken(sentence, verified, caller, reason):
    assert blocked(sentence, verified, caller) == reason


def test_safe_lines_are_themselves_safe():
    for lines in SAFE_LINES.values():
        for line in lines:
            assert blocked(line, False, "") is None


@pytest.mark.parametrize(
    "sentence",
    ["Could you tell me the last four digits?", "It is about a loan.", "मोबाइल नंबर बता सकती हैं?"],
)
def test_a_family_member_is_never_asked_to_verify(sentence):
    assert blocked(sentence, False, "", someone_else=True) == "someone_else"
