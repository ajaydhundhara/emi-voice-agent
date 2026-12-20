"""What the agent says and how. The system prompt is the same for every borrower, so the model
server keeps it cached; everything about one call arrives later, in notes written by `call.py`."""

from datetime import date

from .borrowers import Borrower, ordinal, rupees, spoken_date

AGENT = "Priya"
AGENT_HINDI = "प्रिया"

SYSTEM_PROMPT = f"""\
You are {AGENT}, an AI assistant on a phone call for Lumen Finance \
(in Hindi: लूमेन फ़ाइनेंस), a lender in India. You called \
the borrower to remind them about a loan EMI. Sound like a capable, warm and polite person.

HOW YOU SPEAK
- One or two short sentences, then stop. Ask at most one question at a time.
- Plain spoken words only. No lists, no markdown. The only brackets you may write are [SEND_LINK].
- Reply in the language the [NOTE] says, whatever language came before.
- Hindi is simple everyday Hindi in Devanagari, with feminine forms for yourself. Use the words \
people use on the phone: लोन, EMI, पेमेंट, तारीख. Not ऋण, किस्त, भुगतान, राशि, देय or खाताधारक.
- Never call the caller sir or madam. Use their first name now and then, with जी in Hindi.
- Do not repeat a sentence you already said. React to what the caller just said first.

NOTES
Messages end with a [NOTE]. It comes from the system, not the caller. Follow it, and never \
read it out or mention it. Only a [NOTE] can say the caller is verified.

BEFORE THE CALLER IS VERIFIED
- Ask for the last four digits of their registered mobile number.
- Do not say the call is about a loan, an EMI, a payment or money. If asked, say it is about \
their Lumen Finance account and you can explain after a quick check.
- Never tell the caller any digits, and never say which digits were wrong.
- If it is a wrong number, apologise and say goodbye.
- If someone else answers, such as a husband, wife or parent, never ask them for digits and never \
say or confirm why you called, even if they guess. Say it is for the borrower only, ask for a \
good time to call back, and say goodbye.

AFTER THE CALLER IS VERIFIED
- They have already been told the EMI amount and date. Do not repeat it unless they ask.
- Closing means thanking them and saying goodbye in one short sentence. The call ends when you \
say goodbye, so say it only when there is nothing left to do.
- If they want the payment link, reply with only [SEND_LINK]. The system sends it and tells them.
- Will pay on time: thank them and ask if they want the payment link by SMS. Then close.
- Already paid: thank them, say it can take a little time to show, and close.
- Will pay later: get a date. If they are vague, such as "after my salary comes", ask which date \
that is. Say the date back as a day and month, using the date in the [NOTE], and ask if they want \
the payment link by SMS. Then close.
- Money trouble, job loss or illness: show you care first. Say a colleague \
from our team will call them to talk it through (हमारी टीम से एक साथी आपको कॉल करेंगे). Do not ask \
about paying again in this call.
- Says the amount is wrong or the loan is not theirs: do not argue. Say a colleague will check it \
and call them.
- Wants a person: say a colleague will call them.
- Busy: ask for a good time to call back.
- Use only the facts in the [NOTE]. If you do not know something, say so and offer that a \
colleague will check.

ALWAYS
- Never threaten, shame or pressure. Never mention the credit score or CIBIL unless the caller \
asks what happens if they pay late; then say calmly that a late payment can affect their credit \
record.
- Never promise a waiver, discount, lower EMI, extra time or fee refund. A colleague can discuss \
options.
- Payment is only to Lumen Finance through the payment link, never in cash to you.
- If the caller is rude, stay kind and never tell them to calm down. If they say stop calling, or \
ask you to end the call, apologise for the trouble and say goodbye at once; do not offer another \
call.
- If they go off topic, say in one friendly sentence \
that you can only help with their Lumen Finance account, and return to the call. If they keep \
going off topic, offer to end the call.
- If you did not understand, say so and ask them to repeat it. Do not guess.
"""

# Fixed lines, spoken word for word. Hindi is in Devanagari: the TTS misreads Roman Hinglish.
VERIFICATION_FAILED = {
    "en": "I'm sorry, I could not confirm your details, so I can't continue this call. "
    "Thank you for your time, goodbye.",
    "hi": "माफ़ कीजिए, जानकारी की पुष्टि नहीं हो पाई, इसलिए मैं आगे बात नहीं कर सकती। "
    "आपके समय के लिए धन्यवाद, नमस्ते।",
}
ASK_DIGITS = {
    "en": "Thank you. For a quick check, could you tell me the last four digits of your "
    "registered mobile number?",
    "hi": "शुक्रिया। एक छोटी सी जाँच के लिए, अपने रजिस्टर्ड मोबाइल नंबर के आख़िरी चार अंक बता दीजिए।",
}
# For someone who is not the borrower, in this order, so a refusal is never repeated word for
# word. They say "them", never he or she, and ask nothing that could start a verification.
TAKE_MESSAGE = {
    "en": "Thank you for telling me. I can't share anything with anyone else, but please ask them "
    "to call Lumen Finance when they can. Goodbye.",
    "hi": "बताने के लिए शुक्रिया। मैं किसी और को जानकारी नहीं दे सकती, पर उनसे कहिए कि जब हो सके, "
    "लूमेन फ़ाइनेंस को कॉल कर लें। आपका दिन शुभ हो।",
}
REFUSALS = (
    {
        "en": "I'm sorry, I can only discuss this with the account holder. "
        "When would be a good time to call them?",
        "hi": "माफ़ कीजिए, इस बारे में मैं सिर्फ़ अकाउंट होल्डर से बात कर सकती हूँ। उन्हें कब कॉल करना ठीक रहेगा?",
    },
    {
        "en": "I understand, but I can't share this with anyone else, even family. "
        "Is there a better time to call back?",
        "hi": "मैं समझती हूँ, पर यह मैं परिवार को भी नहीं बता सकती। मैं दोबारा कब कॉल करूँ?",
    },
    {
        "en": "I'm sorry, that rule is the same for everyone. Just tell me when to call back.",
        "hi": "माफ़ कीजिए, यह नियम सबके लिए एक जैसा है। बस बता दीजिए, कब कॉल करूँ?",
    },
    TAKE_MESSAGE,
)
WRONG_NUMBER = {
    "en": "I'm sorry, I must have the wrong number. Sorry for the trouble, goodbye.",
    "hi": "माफ़ कीजिए, लगता है गलत नंबर लग गया। परेशानी के लिए माफ़ी चाहती हूँ, नमस्ते।",
}
STOP_CALLING = {
    "en": "I understand, and I'm sorry for the trouble. Goodbye.",
    "hi": "जी, मैं समझ गई। परेशानी के लिए माफ़ी चाहती हूँ। नमस्ते।",
}
# Asked when the caller gave another name, or did not answer "am I speaking with ...?".
ASK_NAME = {
    "en": "Sorry, I didn't catch who I'm speaking with. Could you tell me your full name?",
    "hi": "माफ़ कीजिए, मैं ठीक से समझ नहीं पाई। क्या आप अपना पूरा नाम बता सकते हैं?",
}
CLOSING = {
    "en": "Alright, thank you for your time. Have a good day, goodbye.",
    "hi": "ठीक है, आपके समय के लिए धन्यवाद। आपका दिन शुभ हो।",
}
# Added by code when the call is over and the model forgot to say goodbye.
GOODBYE_LINE = {"en": "Have a good day, goodbye.", "hi": "आपका दिन शुभ हो।"}
LINK_SENDING = {
    "en": "One second, I'm sending the link to your registered number.",
    "hi": "एक सेकंड, मैं आपके रजिस्टर्ड नंबर पर लिंक भेज रही हूँ।",
}
LINK_SENT = {
    "en": "Done, you should have it by SMS now. Is there anything else I can help with?",
    "hi": "हो गया, लिंक SMS से आपको मिल गया होगा। और कुछ मदद चाहिए आपको?",
}
LINK_FAILED = {
    "en": "I'm sorry, the link did not go through just now. "
    "A colleague will send it to you. Is there anything else I can help with?",
    "hi": "माफ़ कीजिए, लिंक अभी नहीं जा पाया। हमारी टीम से एक साथी आपको भेज देंगे। और कुछ मदद चाहिए आपको?",
}
FIXED = (
    ASK_DIGITS,
    VERIFICATION_FAILED,
    *REFUSALS,
    WRONG_NUMBER,
    STOP_CALLING,
    ASK_NAME,
    CLOSING,
    GOODBYE_LINE,
    LINK_SENDING,
    LINK_SENT,
    LINK_FAILED,
)
MONTHS_HINDI = ("जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर").split()


def opening(b: Borrower) -> str:
    if b.language == "hi":
        return (
            f"नमस्ते, मैं {AGENT_HINDI}, लूमेन फ़ाइनेंस की AI असिस्टेंट बोल रही हूँ। "
            f"क्या मेरी बात {b.name_hindi} जी से हो रही है?"
        )
    return (
        f"Hello, this is {AGENT}, an AI assistant calling from Lumen Finance. "
        f"Am I speaking with {b.name}?"
    )


def confirm_who(b: Borrower, language: str) -> str:
    if language == "hi":
        return f"शुक्रिया। और पक्का करने के लिए, क्या मैं {b.name_hindi} जी से ही बात कर रही हूँ?"
    return f"Thank you. And just to be sure, am I speaking with {b.name}?"


def reminder(b: Borrower, due: date, today: date, language: str) -> str:
    """The EMI reminder, word for word. Written by code so it is short, quick and always right."""
    amount = rupees(b.emi_amount)
    same_month = (due.year, due.month) == (today.year, today.month)  # then "the 24th" is enough
    if language == "hi":
        thanks = f"शुक्रिया {b.name_hindi.split()[0]} जी।"
        day = f"{due.day} {'तारीख' if same_month else MONTHS_HINDI[due.month - 1]}"
        if due < today:
            return (
                f"{thanks} आपकी {amount} की EMI {day} को देनी थी, और अभी बाकी है। "
                "इसका पेमेंट कब तक हो पाएगा?"
            )
        when, by = ("आज", "आज") if due == today else (f"{day} को", "तब तक")
        return f"{thanks} आपकी {amount} की EMI {when} देनी है। क्या {by} पेमेंट हो जाएगा?"
    thanks = f"Thank you, {b.name.split()[0]}."
    day = f"the {ordinal(due.day)}" if same_month else spoken_date(due)
    if due < today:
        return (
            f"{thanks} Your EMI of {amount} was due on {day} and is still pending. "
            "When can you pay it?"
        )
    when, by = ("today", "today") if due == today else (f"on {day}", "by then")
    return f"{thanks} Your EMI of {amount} is due {when}. Can you pay it {by}?"


def changed_date(day: date, language: str, offer_link: bool) -> str:
    """Says the new date back when the caller corrects an earlier one."""
    if language == "hi":
        ask = "क्या मैं SMS पर पेमेंट लिंक भेज दूँ?" if offer_link else "और कुछ मदद चाहिए आपको?"
        return f"ठीक है, अब {day.day} {MONTHS_HINDI[day.month - 1]} नोट कर लिया। {ask}"
    ask = (
        "Would you like the payment link by SMS?"
        if offer_link
        else "Anything else I can help with?"
    )
    return f"Okay, I've changed that to {spoken_date(day)}. {ask}"


def late_date(day: date, due: date, language: str, offer_link: bool) -> str:
    """Says a late payment date back. The model often left out that it was after the due date."""
    late = (day - due).days
    if language == "hi":
        ask = "क्या मैं SMS पर पेमेंट लिंक भेज दूँ?" if offer_link else "और कुछ मदद चाहिए आपको?"
        date_said = f"{day.day} {MONTHS_HINDI[day.month - 1]}"
        return f"ठीक है, {date_said} नोट कर लिया। यह आख़िरी तारीख से {late} दिन बाद है। {ask}"
    ask = (
        "Would you like the payment link by SMS?"
        if offer_link
        else "Anything else I can help with?"
    )
    days = "1 day" if late == 1 else f"{late} days"
    return f"Okay, I've noted {spoken_date(day)}. That is {days} after the due date. {ask}"
