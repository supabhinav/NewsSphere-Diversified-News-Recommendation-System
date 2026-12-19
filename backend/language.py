"""
Languages of the news: English and Hindi.

Articles are tagged by their script (Hindi is written in Devanagari), so
no model is needed to tell them apart. Text processing that splits text
into words uses TOKEN_PATTERN and STOP_WORDS from here, as the default
pattern of scikit-learn cuts Hindi words apart at their vowel signs.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ENGLISH = "en"
HINDI = "hi"

# Shown on the topics page.
LANGUAGES = {ENGLISH: "English", HINDI: "\u0939\u093f\u0928\u094d\u0926\u0940 (Hindi)"}
DEFAULT = (ENGLISH,)

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LETTER = re.compile(r"[^\W\d_]|[\u0900-\u097F]")

# A word: letters, digits and Devanagari signs, two or more.
TOKEN_PATTERN = r"(?u)[\w\u0900-\u0963\u0966-\u097F]{2,}"

# Common Hindi words that say nothing about the topic.
HINDI_STOP_WORDS = frozenset("""
का के की को में से पर और है हैं था थे थी हो होगा होगी होंगे हुआ हुई हुए ने
यह ये वह वे इस इन उस उन एक भी तो ही नहीं न कि जो जब तक लिए साथ बाद अब
कर करने करें किया किए गया गई गए रहा रही रहे दिया दी दिए वाले वाली वाला
तरह कुछ सब बहुत अपने अपनी अपना क्या कौन कैसे क्यों जा जाता जाती जाते
""".split())

STOP_WORDS_SET = ENGLISH_STOP_WORDS | HINDI_STOP_WORDS
STOP_WORDS = sorted(STOP_WORDS_SET)


def detect(text):
    """
    "hi" if at least a third of the letters are Devanagari, else "en".
    """

    if not isinstance(text, str):
        return ENGLISH

    letters = len(LETTER.findall(text))
    hindi = len(DEVANAGARI.findall(text))

    return HINDI if letters and hindi / letters >= 1 / 3 else ENGLISH


def of_article(article):
    language = article.get("Language") if hasattr(article, "get") else None

    if isinstance(language, str) and language in LANGUAGES:
        return language

    return detect(article.get("Title")) if hasattr(article, "get") else ENGLISH


def clean_choice(languages):
    """
    The known languages among `languages`, in a fixed order; English if
    none is left.
    """

    chosen = [code for code in LANGUAGES if code in set(languages or ())]
    return tuple(chosen) or DEFAULT
