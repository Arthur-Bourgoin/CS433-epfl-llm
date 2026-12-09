"""Check filter boundaries, threshold monotonicity, wrapper coverage and B07 plans."""
import json
import math
from pathlib import Path

import my_filters as filters
from scripts.run_experiment import plan


def main():
    campaign = json.loads(Path("experiments/filter_campaign.json").read_text())
    baseline = json.loads(Path("experiments/baselines/B07/config.json").read_text())
    documents = ["", "Hello world.", "abc 123 + =", "a b c d e " * 30,
                 "A rectangle has a length of 12 cm and width of 5 cm. Its area is 60 cm²."]
    assert filters._character_fractions("abc 12 +") == (3 / 6, 1 / 6)
    assert filters._repeated_ngram_fraction("a b c d e f") == 0
    assert filters._repeated_ngram_fraction("a " * 10) == 5 / 6
    for kind, thresholds in filters.THRESHOLDS.items():
        for text in documents:
            decisions = [getattr(filters, function)(text, {"language_score": 0.95, "token_count": 512})
                         for function, _ in sorted(thresholds.items(), key=lambda item: item[1])]
            increasing = kind in {"max_length_tokens", "repetition", "symbol_fraction"}
            assert decisions == sorted(decisions, reverse=not increasing), (kind, text)
        if kind in {"language", "min_length_tokens", "max_length_tokens"}:
            field = "language_score" if kind == "language" else "token_count"
            for function, threshold in thresholds.items():
                assert getattr(filters, function)("example", {field: threshold})
    for entry in campaign:
        path = Path(entry["config"])
        config = json.loads(path.read_text())
        assert config["architecture"] == baseline["architecture"]
        assert config["sft"] == baseline["sft"]
        assert config["pretraining"]["iterations"] == 7246
        assert config["pretraining"]["batch_tokens"] == 524288
        assert config["filter"]["source"] == entry["source"]
        wrapper = Path("runs") / f"{entry['source']}.sh"
        assert entry["source"] in wrapper.read_text()
        assert math.isclose(plan(config)["planned_compute"]["total_flops"], 2.999902738399101e18)
    print(f"All {len(campaign)} filters/wrappers and B07-controlled plans passed")


if __name__ == "__main__":
    main()
