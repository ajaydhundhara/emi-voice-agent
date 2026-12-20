from datetime import date

import pytest

from voice_agent.dates import gave_call_time, payment_date

TODAY = date(2026, 12, 19)  # a Saturday


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("Next Friday", date(2026, 12, 25)),
        ("हां मैं फ्राइडे तक कर दूंगा पेमेंट", date(2026, 12, 25)),
        ("शुक्रवार को", date(2026, 12, 25)),
        ("on Saturday", date(2026, 12, 26)),
        ("tomorrow", date(2026, 12, 20)),
        ("the day after tomorrow", date(2026, 12, 21)),
        ("कल कर दूंगा", date(2026, 12, 20)),
        ("अ मेरे को चार दिन और लग जाएंगे", date(2026, 12, 23)),
        ("I need four more days", date(2026, 12, 23)),
        ("पच्चीस तारीख को", date(2026, 12, 25)),
        ("on the 5th", date(2027, 1, 5)),
        ("I paid two days ago", None),
        ("कल पेमेंट कर दिया", None),
        ("I will pay soon", None),
        ("after my salary comes", None),
    ],
)
def test_the_date_behind_what_the_caller_said(said, expected):
    assert payment_date(said, TODAY) == expected


@pytest.mark.parametrize(
    ("said", "gave"),
    [
        ("She is back at six", True),
        ("No, call her tomorrow evening", True),
        ("after 5 pm", True),
        ("in two weeks", True),
        ("कल रात 8 बजे कॉल कर लेना", True),
        ("एक महीने बाद कॉल कर लेना", True),
        ("She won't be back for at least two months", False),
        ("She is not at home", False),
        ("Look at me, I am her husband", False),
        ("Don't call in the evening", False),
        ("वो आजकल बाहर है", False),
        ("वो 15 20 दिन तक नहीं आएगी", False),
    ],
)
def test_only_a_real_time_counts_as_a_time_to_call_back(said, gave):
    assert gave_call_time(said) == gave


def test_will_pay_is_not_taken_for_paid_and_today_is_a_day():
    today = date(2026, 12, 20)
    assert payment_date("तीन दिन में मैं पूरी रकम चुका दूंगा", today) == date(2026, 12, 23)
    assert payment_date("main aaj hi de dunga", today) == today
    assert payment_date("Not today, on Tuesday", today) == date(2026, 12, 22)
    assert payment_date("payment toh kal hi ho gaya tha", today) is None
