"""Create the agreed B01--B15 iso-FLOP campaign (does not launch jobs)."""
import argparse
import json
from pathlib import Path


ROWS = [
    (8, 512, 0.02, 18568, 379), (8, 512, 0.05, 18000, 947),
    (8, 512, 0.10, 17052, 1895), (10, 640, 0.02, 11229, 229),
    (10, 640, 0.05, 10885, 573), (10, 640, 0.10, 10312, 1146),
    (12, 768, 0.02, 7246, 148), (12, 768, 0.05, 7024, 370),
    (12, 768, 0.10, 6655, 739), (14, 896, 0.02, 4921, 100),
    (14, 896, 0.05, 4770, 251), (14, 896, 0.10, 4519, 502),
    (16, 1024, 0.02, 3481, 71), (16, 1024, 0.05, 3374, 178),
    (16, 1024, 0.10, 3197, 355),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/baselines"))
    args = parser.parse_args()
    for index, (depth, width, fraction, pre_steps, sft_steps) in enumerate(ROWS, 1):
        config = {
            "experiment_id": f"B{index:02d}", "seed": 42,
            "architecture": {"depth": depth, "width": width, "aspect_ratio": 64,
                             "head_dim": 128, "context_length": 1024, "window_pattern": "L"},
            "data_config": "configs/data/baseline.json",
            "pretraining": {
                "mixture": {"fineweb": 1.0, "finemath": 0.0, "codeparrot": 0.0},
                "iterations": pre_steps, "batch_tokens": 524288, "device_batch_size": 16,
                "optimization": {"embedding_lr": 0.3, "unembedding_lr": 0.008,
                                 "matrix_lr": 0.02, "scalar_lr": 0.5, "weight_decay": 0.28,
                                 "warmup_steps": 40, "warmdown_ratio": 0.65, "final_lr_frac": 0.05},
                "eval_every": 1000, "eval_tokens": 524288, "save_every": 1000,
            },
            "sft": {
                "mixture": {"gsm8k": 4, "mbpp": 8, "tinygsm": 1, "smoltalk": 1},
                "repeat_to_iterations": True, "iterations": sft_steps,
                "target_budget_fraction": fraction, "batch_tokens": 524288,
                "device_batch_size": 16, "load_optimizer": 1,
                "optimization": {"init_lr_frac": 0.8, "warmup_ratio": 0.0,
                                 "warmdown_ratio": 0.5, "final_lr_frac": 0.0},
                "eval_every": 200, "eval_tokens": 524288, "save_every": 200,
            },
            "rl": {"enabled": False},
            "evaluation": {
                "suite": "data/val", "batch_size": 256,
                "loss_sources": {"fineweb": "fineweb", "finemath": "finemath_validation",
                                 "codeparrot": "codeparrot_validation"},
                "loss_tokens_per_source": 524288, "loss_device_batch_size": 4,
            },
            "runtime": {"partition": "champollion", "num_gpus": 8, "time_limit": "04:00:00"},
        }
        path = args.root / config["experiment_id"] / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if json.loads(path.read_text()) != config:
                raise FileExistsError(f"Refusing to overwrite a different config: {path}")
        else:
            path.write_text(json.dumps(config, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
