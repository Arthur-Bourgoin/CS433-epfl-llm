"""Verify complete score caches and build a catalog source and B07 input config."""
import copy
import json
import os
from pathlib import Path
import sqlite3

from scripts.run_experiment import plan, write_json


def main():
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    total = kept = tokens = 0
    reports = []
    for i in range(6):
        report = json.loads(Path(f"results/kimi-throughput-part-{i}.json").read_text())
        assert report["status"] == "finished", i
        db = sqlite3.connect(f"file:{base}/selection/kimi-704-2048-part-{i}.sqlite?mode=ro", uri=True)
        count = accepted = prompt_tokens = completion_tokens = 0
        for digest, value in db.execute("SELECT hash, result FROM scores"):
            assert int(digest[:16], 16) % 6 == i
            r = json.loads(value)
            count += 1
            accepted += r["decision"]["keep"]
            prompt_tokens += r["usage"]["prompt_tokens"]
            completion_tokens += r["usage"]["completion_tokens"]
        assert count == report["documents_scored"] and accepted == report["kept"]
        total += count
        kept += accepted
        tokens += prompt_tokens + completion_tokens
        reports.append({"partition": i, "documents": count, "kept": accepted,
                        "config_hash": report["config_hash"]})
    assert total == 737022 and kept == 10908
    data_flops = 2 * 32_000_000_000 * tokens
    source = "fineweb_kimi_704_2048"
    spec = {"registry": "fineweb", "num_shards": 4, "filter": "kimi_filters:keep_prefiltered",
            "data_flops": data_flops,
            "notes": "Kimi-K2.5 local INT4; 32B active; seed 42, prompt c355f0c; six cached hash partitions; quality>=2 relevance>=1 after five-filter 704-2048 preselection. See experiments/kimi_training/K01/selection.json"}
    write_json(Path("configs/data/kimi_selected.json"), {"pretrain": {source: spec}})
    config = copy.deepcopy(json.loads(Path("experiments/baselines/B07/config.json").read_text()))
    config["experiment_id"] = "K01"
    config["data_config"] = "configs/data/kimi_selected.json"
    config["pretraining"]["mixture"] = {source: 1.0}
    # Keep baseline's reporting labels even though sources have validation suffixes.
    config["evaluation"]["loss_sources"] = {"fineweb": "fineweb", "finemath": "finemath_validation", "codeparrot": "codeparrot_validation"}
    directory = Path("experiments/kimi_training/K01")
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "results.json").exists():
        raise FileExistsError(directory / "results.json")
    plan(copy.deepcopy(config))
    write_json(directory / "config.json", config)
    write_json(directory / "selection.json", {"scored_unique_documents": total, "accepted_unique_documents": kept,
               "data_flops": data_flops, "scored_tokens_including_prompt_and_output": tokens, "partitions": reports,
               "note": "Counts precede official deduplication/decontamination and train/val split. Pilot-only scoring excluded."})
    print(f"Verified {total} scores; {kept} accepted; C_data={data_flops:.6e}", flush=True)


if __name__ == "__main__":
    main()
