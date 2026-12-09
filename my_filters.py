"""Filters"""

from collections import Counter
from collections.abc import Mapping
import re
from typing import Any


_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_REPETITION_NGRAM_SIZE = 5
THRESHOLDS = {
    "language": {
        "language_score_085": 0.85,
        "language_score_087": 0.87,
        "language_score_089": 0.89,
        "language_score_091": 0.91,
        "language_score_093": 0.93,
        "language_score_095": 0.95,
        "language_score_097": 0.97,
        "language_score_099": 0.99,
    },
    "min_length_tokens": {
        "length_min_tokens_256": 256,
        "length_min_tokens_320": 320,
        "length_min_tokens_384": 384,
        "length_min_tokens_448": 448,
        "length_min_tokens_512": 512,
        "length_min_tokens_576": 576,
        "length_min_tokens_640": 640,
        "length_min_tokens_704": 704,
        "length_min_tokens_768": 768,
    },
    "max_length_tokens": {
        "length_max_tokens_2048": 2_048,
        "length_max_tokens_3072": 3_072,
        "length_max_tokens_4096": 4_096,
        "length_max_tokens_5120": 5_120,
        "length_max_tokens_6144": 6_144,
        "length_max_tokens_7168": 7_168,
        "length_max_tokens_8192": 8_192,
        "length_max_tokens_9216": 9_216,
        "length_max_tokens_10240": 10_240,
        "length_max_tokens_11264": 11_264,
        "length_max_tokens_12288": 12_288,
        "length_max_tokens_13312": 13_312,
        "length_max_tokens_14336": 14_336,
        "length_max_tokens_15360": 15_360,
        "length_max_tokens_16384": 16_384,
    },
    "repetition": {
        "repetition_max_001": 0.01,
        "repetition_max_002": 0.02,
        "repetition_max_003": 0.03,
        "repetition_max_004": 0.04,
        "repetition_max_005": 0.05,
        "repetition_max_006": 0.06,
        "repetition_max_007": 0.07,
        "repetition_max_008": 0.08,
        "repetition_max_009": 0.09,
        "repetition_max_010": 0.10,
    },
    "alphabetic_fraction": {
        "alphabetic_fraction_090": 0.90,
        "alphabetic_fraction_091": 0.91,
        "alphabetic_fraction_092": 0.92,
        "alphabetic_fraction_093": 0.93,
        "alphabetic_fraction_094": 0.94,
        "alphabetic_fraction_095": 0.95,
        "alphabetic_fraction_096": 0.96,
        "alphabetic_fraction_097": 0.97,
        "alphabetic_fraction_098": 0.98,
        "alphabetic_fraction_099": 0.99,
    },
    "symbol_fraction": {
        "symbol_fraction_001": 0.01,
        "symbol_fraction_002": 0.02,
        "symbol_fraction_003": 0.03,
        "symbol_fraction_004": 0.04,
        "symbol_fraction_005": 0.05,
        "symbol_fraction_006": 0.06,
        "symbol_fraction_007": 0.07,
        "symbol_fraction_008": 0.08,
        "symbol_fraction_009": 0.09,
        "symbol_fraction_010": 0.10,
    },
}


def _record_number(record: Mapping[str, Any], key: str) -> float:
    if key not in record:
        raise KeyError(f"FineWeb filter requires record field {key!r}")
    value = record[key]
    if isinstance(value, bool):
        raise TypeError(f"FineWeb record field {key!r} must be numeric, got bool")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"FineWeb record field {key!r} must be numeric, got {value!r}") from exc


def _nonempty_text(document: str) -> str:
    if not isinstance(document, str):
        raise TypeError(f"FineWeb document must be str, got {type(document).__name__}")
    return document


def _keep_min_language_score(record: Mapping[str, Any], threshold: float) -> bool:
    return _record_number(record, "language_score") >= threshold


def language_score_085(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_085"])


def language_score_087(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_087"])


def language_score_089(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_089"])


def language_score_091(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_091"])


def language_score_093(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_093"])


def language_score_095(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_095"])


def language_score_097(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_097"])


def language_score_099(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_language_score(record, THRESHOLDS["language"]["language_score_099"])


def _keep_min_tokens(record: Mapping[str, Any], threshold: int) -> bool:
    return _record_number(record, "token_count") >= threshold


def length_min_tokens_256(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_256"])


def length_min_tokens_320(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_320"])


def length_min_tokens_384(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_384"])


def length_min_tokens_448(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_448"])


def length_min_tokens_512(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_512"])


def length_min_tokens_576(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_576"])


def length_min_tokens_640(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_640"])


def length_min_tokens_704(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_704"])


def length_min_tokens_768(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_tokens(record, THRESHOLDS["min_length_tokens"]["length_min_tokens_768"])


def _keep_max_tokens(record: Mapping[str, Any], threshold: int) -> bool:
    return _record_number(record, "token_count") <= threshold


def length_max_tokens_2048(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_2048"])


def length_max_tokens_3072(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_3072"])


def length_max_tokens_4096(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_4096"])


def length_max_tokens_5120(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_5120"])


def length_max_tokens_6144(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_6144"])


def length_max_tokens_7168(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_7168"])


def length_max_tokens_8192(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_8192"])


def length_max_tokens_9216(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_9216"])


def length_max_tokens_10240(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_10240"])


def length_max_tokens_11264(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_11264"])


def length_max_tokens_12288(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_12288"])


def length_max_tokens_13312(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_13312"])


def length_max_tokens_14336(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_14336"])


def length_max_tokens_15360(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_15360"])


def length_max_tokens_16384(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_tokens(record, THRESHOLDS["max_length_tokens"]["length_max_tokens_16384"])


def _repeated_ngram_fraction(document: str) -> float:
    words = _WORD_RE.findall(_nonempty_text(document).lower())
    n = _REPETITION_NGRAM_SIZE
    total = len(words) - n + 1
    if total <= 0:
        return 0.0
    counts = Counter(tuple(words[i:i + n]) for i in range(total))
    repeated = sum(count - 1 for count in counts.values())
    return repeated / total


def repetition_max_001(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_001"]


def repetition_max_002(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_002"]


def repetition_max_003(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_003"]


def repetition_max_004(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_004"]


def repetition_max_005(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_005"]


def repetition_max_006(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_006"]


def repetition_max_007(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_007"]


def repetition_max_008(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_008"]


def repetition_max_009(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_009"]


def repetition_max_010(document: str, record: Mapping[str, Any]) -> bool:
    return _repeated_ngram_fraction(document) <= THRESHOLDS["repetition"]["repetition_max_010"]


def _character_fractions(document: str) -> tuple[float, float]:
    text = _nonempty_text(document)
    non_whitespace = [char for char in text if not char.isspace()]
    if not non_whitespace:
        return 0.0, 1.0
    alphabetic = sum(char.isalpha() for char in non_whitespace)
    symbols = sum(not char.isalnum() for char in non_whitespace)
    denominator = len(non_whitespace)
    return alphabetic / denominator, symbols / denominator


def _keep_min_alphabetic_fraction(document: str, threshold: float) -> bool:
    alphabetic_fraction, _ = _character_fractions(document)
    return alphabetic_fraction >= threshold


def alphabetic_fraction_090(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_090"])


def alphabetic_fraction_091(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_091"])


def alphabetic_fraction_092(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_092"])


def alphabetic_fraction_093(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_093"])


def alphabetic_fraction_094(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_094"])


def alphabetic_fraction_095(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_095"])


def alphabetic_fraction_096(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_096"])


def alphabetic_fraction_097(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_097"])


def alphabetic_fraction_098(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_098"])


def alphabetic_fraction_099(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_min_alphabetic_fraction(document, THRESHOLDS["alphabetic_fraction"]["alphabetic_fraction_099"])


def _keep_max_symbol_fraction(document: str, threshold: float) -> bool:
    _, symbol_fraction = _character_fractions(document)
    return symbol_fraction <= threshold


def symbol_fraction_001(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_001"])


def symbol_fraction_002(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_002"])


def symbol_fraction_003(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_003"])


def symbol_fraction_004(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_004"])


def symbol_fraction_005(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_005"])


def symbol_fraction_006(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_006"])


def symbol_fraction_007(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_007"])


def symbol_fraction_008(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_008"])


def symbol_fraction_009(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_009"])


def symbol_fraction_010(document: str, record: Mapping[str, Any]) -> bool:
    return _keep_max_symbol_fraction(document, THRESHOLDS["symbol_fraction"]["symbol_fraction_010"])


def best_five_combined(document: str, record: Mapping[str, Any]) -> bool:
    """Intersection of the five best filter families at their best observed thresholds."""
    return (length_min_tokens_256(document, record)
            and length_max_tokens_6144(document, record)
            and language_score_093(document, record)
            and alphabetic_fraction_090(document, record)
            and repetition_max_008(document, record))
