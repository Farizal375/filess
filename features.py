"""Ekstraksi fitur leksikal dari URL (tanpa perlu mengakses internet)."""
import math
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "update", "secure", "account", "bank",
    "confirm", "password", "paypal", "free", "bonus", "webscr", "ebay", "wallet",
]
SHORTENERS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly"]
RISKY_TLDS = [".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".click", ".work", ".zip"]
IP_PATTERN = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    probs = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probs)


def _parse(url: str):
    url = str(url).strip()
    to_parse = url if "://" in url else "http://" + url
    try:
        return url, urlparse(to_parse)
    except ValueError:
        return url, urlparse("http://invalid")


def extract_features(url: str) -> dict:
    url, p = _parse(url)
    host = (p.hostname or "").lower()
    lower = url.lower()
    parts = host.split(".") if host else []
    n = max(len(url), 1)

    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(p.path),
        "query_length": len(p.query),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_digits": sum(c.isdigit() for c in url),
        "digit_ratio": sum(c.isdigit() for c in url) / n,
        "num_special": sum(not c.isalnum() for c in url),
        "num_params": url.count("&") + (1 if p.query else 0),
        "has_at": int("@" in url),
        "has_ip": int(bool(IP_PATTERN.match(host))),
        "has_https": int(p.scheme == "https"),
        "num_subdomains": max(len(parts) - 2, 0),
        "double_slash_in_path": int("//" in p.path),
        "has_port": int(p.port is not None) if _safe_port(p) else 0,
        "suspicious_word_count": sum(w in lower for w in SUSPICIOUS_WORDS),
        "is_shortener": int(any(s in host for s in SHORTENERS)),
        "risky_tld": int(any(host.endswith(t) for t in RISKY_TLDS)),
        "entropy": _entropy(url),
        "host_entropy": _entropy(host),
    }


def _safe_port(p):
    try:
        return p.port
    except ValueError:
        return None
