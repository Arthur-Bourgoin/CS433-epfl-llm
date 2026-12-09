"""Measure held-out next-token cross entropy (nats/token) per pretraining source.

This is a diagnostic, separate from the fixed official benchmark evaluation.
Run with torchrun for distributed probes. Reports both base and final checkpoints.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_init, compute_cleanup
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, help='JSON mapping stage to model spec')
    parser.add_argument("--sources", required=True, help='JSON mapping label to built source')
    parser.add_argument("--tokens", type=int, default=524288)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ddp, rank, _, world, device = compute_init("cuda")
    results = {}
    for stage, spec in json.loads(args.models).items():
        model, tokenizer, _ = load_model_spec(spec, device, phase="eval")
        seq_len = model.config.sequence_len
        steps = max(1, args.tokens // (args.device_batch_size * seq_len * world))
        results[stage] = {}
        for label, source in json.loads(args.sources).items():
            loader = tokenizing_distributed_data_loader_bos_bestfit(
                tokenizer, args.device_batch_size, seq_len, "val", [(source, 1.0)], device=device)
            totals = torch.zeros(2, dtype=torch.float64, device=device)
            with torch.inference_mode():
                for _ in range(steps):
                    x, y = next(loader)
                    totals[0] += model(x, y, loss_reduction="sum").double()
                    totals[1] += y.numel()
            if ddp:
                dist.all_reduce(totals)
            results[stage][label] = {"cross_entropy": float(totals[0] / totals[1]),
                                     "tokens": int(totals[1]), "source": source}
            if rank == 0:
                print(f"{stage}/{label}: {results[stage][label]}", flush=True)
        del model
        torch.cuda.empty_cache()
    if rank == 0:
        args.output.write_text(json.dumps({"metric": "cross_entropy_nats_per_token",
                                           "stages": results}, indent=2) + "\n")
    compute_cleanup()


if __name__ == "__main__":
    main()
