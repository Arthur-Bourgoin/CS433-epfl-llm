"""Generate 15 identical-seed B07 runs with a 60/20/20 pretraining mixture."""
import copy
import json
from pathlib import Path


def main():
    baseline = json.loads(Path("experiments/baselines/B07/config.json").read_text())
    for index in range(1, 16):
        config = copy.deepcopy(baseline)
        config["experiment_id"] = f"V{index:02d}"
        config["seed"] = 42
        config["data_config"] = "configs/data/mixture_variance.json"
        config["pretraining"]["mixture"] = {"fineweb": 0.6, "finemath": 0.2, "codeparrot": 0.2}
        config["evaluation"]["loss_sources"] = {s: s for s in ("fineweb", "finemath", "codeparrot")}
        config["runtime"]["partition"] = "champollion"
        config["replicate"] = index
        config["variance_protocol"] = "same seed, same corpus/order, eight A100-80GB GPUs; no checkpoint sharing"
        path = Path("experiments/mixture_variance") / config["experiment_id"] / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text()) != config:
            raise FileExistsError(path)
        path.write_text(json.dumps(config, indent=2) + "\n")
    print("Created V01–V15 (seed 42, FineWeb/FineMath/CodeParrot = 0.6/0.2/0.2)")


if __name__ == "__main__":
    main()
