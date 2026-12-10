"""Fixed, score-blind selections and balanced round-robin variance experiment plan."""
import json
import random
from pathlib import Path

ROOT = Path("experiments/variance_decomposition")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    population = [f"V{i:02d}" for i in range(1, 16)]
    inference = random.Random(20261210).sample(population, 5)
    sft = random.Random(20261211).sample(population, 3)
    recipe = json.loads(Path("experiments/mixture_variance/V01/config.json").read_text())
    entries = {"inference": [], "sft": []}
    for kind, selected, scheduling_seed in [("inference", inference, 20261212), ("sft", sft, 20261213)]:
        rng = random.Random(scheduling_seed)
        for repetition in range(1, 21):
            order = selected.copy()
            rng.shuffle(order)
            for checkpoint in order:
                index = len(entries[kind])
                eid = ("I" if kind == "inference" else "S") + f"{index+1:03d}"
                config = {"id": eid, "kind": kind, "parent": checkpoint, "repetition": repetition,
                          "seed": 42, "selection_seed": 20261210 if kind == "inference" else 20261211,
                          "schedule_seed": scheduling_seed, "recipe": recipe,
                          "output_tag": f"arthur_variance_{eid}", "source_step": 148 if kind == "inference" else 7246}
                path = ROOT / kind / eid / "config.json"
                if path.exists() and json.loads(path.read_text()) != config:
                    raise FileExistsError(path)
                write(path, config)
                entries[kind].append(str(path))
    selection = {"population": population, "inference_parents": inference, "sft_parents": sft,
                 "inference_selection_seed": 20261210, "sft_selection_seed": 20261211,
                 "note": "Python random.Random.sample before reading scores; execution seed stays 42.",
                 "pilot": entries["sft"][0], "entries": entries}
    write(ROOT / "plan.json", selection)
    print(json.dumps({k: v for k, v in selection.items() if k != "entries"}, indent=2))


if __name__ == "__main__":
    main()
