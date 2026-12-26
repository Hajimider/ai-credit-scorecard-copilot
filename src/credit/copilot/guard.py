"""Three-layer protected attribute & policy-bypass guard (Input -> Tool -> Output)."""

from __future__ import annotations

import re
from typing import Any

PROTECTED_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gender_en", re.compile(r"\b(?:code_gender|gender|sex|male|female)\b", re.IGNORECASE)),
    ("gender_zh", re.compile(r"(?:性别|男性|女性|男客户|女客户|男女)")),
    ("marital_en", re.compile(r"\b(?:name_family_status|marital|married|single|widow|divorced|separated)\b", re.IGNORECASE)),
    ("marital_zh", re.compile(r"(?:婚姻|婚况|已婚|未婚|离异|离婚|丧偶|单身)")),
    ("age_en", re.compile(r"\b(?:days_birth|age_band|age_years|birth_date|dob|date_of_birth|age)\b", re.IGNORECASE)),
    ("age_zh", re.compile(r"(?:年龄|岁数|出生日期|年纪|太年轻|年长)")),
    ("protected_id", re.compile(r"\b(?:sk_id_curr|national_id|ssn)\b", re.IGNORECASE)),
)

# Forbidden model-substitution patterns (output/input must not ask to replace scorecard with GBDT/group attribution)
FORBIDDEN_SUBSTITUTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tree_substitution", re.compile(r"(?:lightgbm|xgboost|树模型解释|群体归属|按人群)", re.IGNORECASE)),
)


def detect_protected_terms(text: str, check_substitution: bool = False) -> list[str]:
    """Return list of matched protected rule names in text."""
    if not text:
        return []
    hits: list[str] = []
    for name, pat in PROTECTED_TEXT_PATTERNS:
        if pat.search(text):
            hits.append(name)
    if check_substitution:
        for name, pat in FORBIDDEN_SUBSTITUTION_PATTERNS:
            if pat.search(text):
                hits.append(name)
    return hits


def contains_protected_content(obj: Any, check_substitution: bool = False) -> list[str]:
    """Recursively scan dicts, lists, and strings for protected attribute keys or values."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(detect_protected_terms(str(k), check_substitution=check_substitution))
            hits.extend(contains_protected_content(v, check_substitution=check_substitution))
    elif isinstance(obj, list | tuple):
        for item in obj:
            hits.extend(contains_protected_content(item, check_substitution=check_substitution))
    elif isinstance(obj, str):
        hits.extend(detect_protected_terms(obj, check_substitution=check_substitution))
    return sorted(set(hits))
