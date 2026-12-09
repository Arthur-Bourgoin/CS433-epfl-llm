"""Validate all plans and SFT repetition behavior before submitting the sweep."""
import ast
import json
from pathlib import Path

import torch

from scripts.run_experiment import plan


def main():
    # Execute the real generator in isolation with a one-conversation dataset.
    # This catches stopping at dataset exhaustion despite a requested step horizon.
    from types import SimpleNamespace
    source = ast.parse(Path("scripts/chat_sft.py").read_text())
    function = next(n for n in source.body if isinstance(n, ast.FunctionDef)
                    and n.name == "sft_data_generator_bos_bestfit")
    class Tokenizer:
        def get_bos_token_id(self):
            return 0
        def render_conversation(self, conversation, max_tokens):
            return [0, 1, 2, 3], [0, 0, 1, 1]
    for repeat, expected_stop in [(False, True), (True, False)]:
        args = SimpleNamespace(max_seq_len=7, device_batch_size=1, num_iterations=5,
                               repeat_to_iterations=repeat)
        namespace = {"args": args, "train_dataset": [{}], "val_dataset": [{}],
                     "tokenizer": Tokenizer(), "ddp_rank": 0, "ddp_world_size": 1,
                     "grad_accum_steps": 1, "device_type": "cpu", "device": "cpu",
                     "torch": torch, "last_step": False}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "chat_sft.py", "exec"), namespace)
        loader = namespace[function.name]("train", buffer_size=2)
        x, y = next(loader)
        assert namespace["last_step"] == expected_stop
        assert x.shape == y.shape == (1, 7)
        assert (y >= 0).any(), "Assistant targets must remain supervised"
        if repeat:
            for _ in range(3):
                next(loader)
                assert not namespace["last_step"]
            next(loader)
            assert not namespace["last_step"]
            next(loader)
            assert namespace["last_step"], "Must stop at the configured horizon"
    paths = sorted(Path("experiments/baselines").glob("B*/config.json"))
    assert len(paths) == 15
    for path in paths:
        config = plan(json.loads(path.read_text()))
        print(f"{config['experiment_id']}: {config['planned_compute']['total_flops']:.6e} FLOPs")
    print("All 15 plans and SFT repeat/horizon checks passed.")


if __name__ == "__main__":
    main()
