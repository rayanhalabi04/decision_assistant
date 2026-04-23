import re
import pandas as pd

URGENT_WORDS = {
    "urgent", "asap", "immediately", "emergency", "outage", "down",
    "blocked", "locked", "fraud", "charged", "double charged", "payment",
    "refund", "cannot access", "can't access", "error", "failed"
}

MEDIUM_WORDS = {
    "issue", "problem", "not working", "delay", "help", "wrong",
    "missing", "unable", "failed", "support", "reply"
}

LOW_WORDS = {
    "question", "feature", "suggestion", "feedback", "thanks",
    "thank you", "wondering", "ask", "curious"
}

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def count_keyword_hits(text: str, keywords: set[str]) -> int:
    return sum(1 for kw in keywords if kw in text)

def build_features(text: str) -> pd.DataFrame:
    cleaned = clean_text(text)

    words = text.split()
    clean_words = cleaned.split()
    upper_tokens = [w for w in words if w.isupper() and len(w) > 1]
    all_caps_ratio = len(upper_tokens) / len(words) if words else 0.0

    row = {
        "text": text,
        "clean_text": cleaned,
        "char_count": len(text),
        "word_count": len(words),
        "clean_char_count": len(cleaned),
        "clean_word_count": len(clean_words),
        "exclam_count": text.count("!"),
        "question_count": text.count("?"),
        "all_caps_ratio": all_caps_ratio,
        "urgent_hits": count_keyword_hits(cleaned, URGENT_WORDS),
        "medium_hits": count_keyword_hits(cleaned, MEDIUM_WORDS),
        "low_hits": count_keyword_hits(cleaned, LOW_WORDS),
    }

    return pd.DataFrame([row])