"""Selection hooks for the official SFT preparation pipeline."""

from functools import lru_cache
import sys

from nanochat.tokenizer import get_tokenizer
from scripts.compute_sft_token_masses import conversation_counts


CONTEXT_LENGTH = 1024


@lru_cache(maxsize=1)
def _tokenizer():
    return get_tokenizer()


def keep_supervision_1024_005_010(document, _record):
    """At T=1024, keep rows with positive supervision and either ratio above or on its threshold."""
    tokenizer = _tokenizer()
    length, retained, truncated = conversation_counts(tokenizer, document, CONTEXT_LENGTH + 1)
    if retained == 0:
        return False
    if 20 * retained >= length or not truncated:
        return True

    # Only a cropped, low-density row with positive supervision needs the
    # uncapped denominator. The first token has no shifted training target.
    _, mask = tokenizer.render_conversation(document, max_tokens=sys.maxsize)
    return 10 * retained >= sum(mask[1:])
