"""Reinterpret cached Kimi scores without new inference; configure two B07 tests."""
import copy
import json
import os
from pathlib import Path
import sqlite3

from scripts.run_experiment import plan, write_json


def main():
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    count = original_kept = quality_kept = tokens = 0
    histogram = {}
    for index in range(6):
        report = json.loads(Path(f"results/kimi-throughput-part-{index}.json").read_text())
        assert report["status"] == "finished"
        db = sqlite3.connect(f"file:{base}/selection/kimi-704-2048-part-{index}.sqlite?mode=ro", uri=True)
        n = 0
        for (value,) in db.execute("SELECT result FROM scores"):
            result = json.loads(value)
            d = result["decision"]
            n += 1
            original_kept += int(d["quality"] >= 2 and d["relevance"] >= 1)
            quality_kept += int(d["quality"] >= 2)
            tokens += result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"]
            key = f"quality={d['quality']},relevance={d['relevance']}"
            histogram[key] = histogram.get(key, 0) + 1
        assert n == report["documents_scored"]
        count += n
    assert count == 737022
    data_flops = 2 * 32_000_000_000 * tokens
    audit = {"scored_unique_documents": count, "original_accepted_unique": original_kept,
             "quality_2_accepted_unique": quality_kept, "score_histogram": histogram,
             "data_flops": data_flops, "new_scoring_flops": 0,
             "note": "Reused scores from the full six-partition campaign; raw duplicates/split handled by official pipeline."}
    write_json(Path("results/kimi_variant_audit.json"), audit)
    sources = {
        "fineweb_kimi_reject_only": "kimi_filters:keep_unscored_or_accepted",
        "fineweb_kimi_quality2": "kimi_filters:keep_scored_quality_2",
    }
    specs = {name: {"registry": "fineweb", "num_shards": 4, "filter": function,
                    "data_flops": data_flops, "notes": "Reuses Kimi-K2.5 cached scores; no new inference. See results/kimi_variant_audit.json"}
             for name, function in sources.items()}
    write_json(Path("configs/data/kimi_variants.json"), {"pretrain": specs})
    baseline = json.loads(Path("experiments/baselines/B07/config.json").read_text())
    for index, source in enumerate(sources, 2):
        config = copy.deepcopy(baseline)
        config["experiment_id"] = f"K{index:02d}"
        config["data_config"] = "configs/data/kimi_variants.json"
        config["pretraining"]["mixture"] = {source: 1.0}
        config["selection_variant"] = sources[source]
        directory = Path("experiments/kimi_training") / config["experiment_id"]
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "results.json").exists():
            raise FileExistsError(directory / "results.json")
        plan(copy.deepcopy(config))
        write_json(directory / "config.json", config)
        write_json(directory / "selection.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
