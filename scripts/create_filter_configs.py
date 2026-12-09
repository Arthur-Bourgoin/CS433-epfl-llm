"""Generate B07-controlled experiments for every declared FineWeb filter threshold."""
import copy
import json
from pathlib import Path

import my_filters


def main():
    baseline = json.loads(Path("experiments/baselines/B07/config.json").read_text())
    candidates = json.loads(Path("configs/data/fineweb_filter_candidates.json").read_text())
    functions = {function: (kind, threshold) for kind, thresholds in my_filters.THRESHOLDS.items()
                 for function, threshold in thresholds.items()}
    sources = []
    for index, (source, spec) in enumerate(
            ((name, spec) for name, spec in candidates["pretrain"].items() if "filter" in spec), 1):
        function = spec["filter"].split(":")[1]
        kind, threshold = functions[function]
        config = copy.deepcopy(baseline)
        config["experiment_id"] = f"F{index:02d}"
        config["model_tag"] = f"rayane_filter_{source}"
        config["data_config"] = "configs/data/fineweb_filter_candidates.json"
        config["pretraining"]["mixture"] = {source: 1.0}
        config["filter"] = {"source": source, "type": kind, "function": function,
                            "threshold": threshold, "reference": "B07"}
        path = Path("experiments/fineweb_filters") / config["experiment_id"] / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError(path)
        path.write_text(json.dumps(config, indent=2) + "\n")
        sources.append({"experiment_id": config["experiment_id"], "source": source,
                        "config": str(path), "filter_type": kind, "threshold": threshold})
    assert len(sources) == len(functions) == 62
    Path("experiments/filter_campaign.json").write_text(json.dumps(sources, indent=2) + "\n")
    print(f"Generated {len(sources)} B07-controlled experiments")


if __name__ == "__main__":
    main()
