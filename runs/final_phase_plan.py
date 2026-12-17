"""Reconstruct the proposed final-phase design from the committed campaign archives."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINALS = RESULTS / "final_sft_exploration"
ABLATION = RESULTS / "size_budget_ablation"
BUDGET = 3_000_000_000_000_000_000
FLOPS_D12 = 773_851_824
CONTEXT = 1024
SOURCES = ("gsm8k", "tinygsm", "metamathqa", "mbpp", "magicoder_filtered", "smoltalk_filtered")
PENDING_JOBS = {"221928": "85/15 PT at 6802", "221940": "top3 8% SFT", "221943": "top4 8% SFT"}
ORIGINALS = {
    "90": "final-fm25-0-90-10-s16",
    "85": "final-fm25-0-85-15-s13",
    "60": "final-finemath-25-0-60-40-s13",
}
SHORT = {
    "90-6654": "sb-parent-a9b88b38208db4c4",
    "85-6654": "sb-parent-7893a76daa7127aa",
    "60-6654": "sb-parent-2a4079304dc0a373",
    "90-6802": "sb-parent-4d1c0d1cf73aab9f",
    "60-6802": "sb-parent-eefb044633e9b65f",
}
SUBSETS = {"code/mbpp_easy": 91, "code/python_math": 200, "math/arithmetic": 200, "math/gsm8k_easy": 147}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_plan():
    final_design = read(FINALS / "design.json")
    archive = read(FINALS / "audit-export.json")
    executions = {x["tag"]: x for x in archive["executions"]}
    ablation = read(ABLATION / "design.json")
    snapshot = {x["tag"]: x for x in read(ABLATION / "execution-snapshot.json")}
    arch = ablation["recipe"]["architecture"]
    references = {}
    for pair, tag in ORIGINALS.items():
        result = executions[tag]["result"]
        ref = result["parent"]
        references[pair] = {
            **ref, "archived_flops": result["compute_ledger"]["stages"][0]["flops"],
            "architecture": arch, "p": [0, int(pair) / 100, (100 - int(pair)) / 100],
        }
    for key, tag in {**SHORT, "d14-q1": "sb-parent-1035720140298732",
                     "d14-q2": "sb-parent-a293b9b786f58101"}.items():
        result = snapshot[tag]["artifacts"]["results.json"]
        references[key] = {
            **result["stages"]["pretraining"]["checkpoint"],
            "architecture": result["architecture"],
            "archived_flops": result["compute_ledger"]["train_flops"],
            "p": next(x["p"] for x in ablation["parents"] if x["tag"] == tag),
        }
    for pair in ("90", "60"):
        tag = ORIGINALS[pair]
        protected = FINALS / "protected" / tag
        anchor = read(protected / "meta_000148.json")
        for step in (100, 148):
            item = next(x for x in archive["evaluations"] if x["tag"] == tag and x["checkpoint_step"] == step) if step == 100 else None
            ledger = (item["metadata"] if item else anchor)["compute_ledger"]
            references[f"{pair}-sft-{step}"] = {
                "source": "sft", "tag": tag, "step": step, "architecture": arch,
                "stage_uids": [s["uid"] for s in ledger["stages"]],
                "metadata_identity": identity(item["metadata"] if item else anchor),
                "archived_flops": ledger["train_flops"],
            }
            if step == 148:
                references[f"{pair}-sft-{step}"]["protected_hashes"] = read(protected / "SHA256SUMS.json")
    item = snapshot["sb-top3-d12-sft10"]
    score = next(x["evaluation"] for x in item["evaluations"] if x["step"] == 148)
    references["top3-sft-148"] = {
        "source": "sft", "tag": item["tag"], "step": 148, "architecture": arch,
        "parent_uid": item["artifacts"]["results.json"]["parent"]["stage_uids"][0],
        "archived_flops": score["budget"]["total_flops"],
    }
    panel = {i: final_design["shared_panel"][i]["q"] for i in (0, 3, 8, 11, 13, 14, 16)}
    historical = executions[ORIGINALS["90"]]["config"]
    trials = []

    def add_sft(arm, wave, parent, slot, lr, batch, steps, micro=8, suffix="", lane="strict"):
        tag = f"fp-{arm.lower()}-{parent}-q{slot:02}-lr{round(lr * 100):02}-b{batch}{suffix}"
        stage = {"iterations": steps, "batch_size": batch, "batch_tokens": batch * CONTEXT,
                 "device_batch_size": micro, "repeat_to_iterations": True, "load_optimizer": 1,
                 "eval_every": historical["sft"]["eval_every"], "eval_tokens": historical["sft"]["eval_tokens"],
                 "save_every": -1, "pool_margin": 1.1,
                 "save_steps": ([148, 250] if batch == 512 else [296, 500]) if arm == "B" else [],
                 "optimization": {**historical["sft"]["optimization"], "init_lr_frac": lr}}
        ref = references[parent]
        trials.append({"id": tag, "arm": arm, "wave": wave, "lane": lane, "stage": "sft",
                       "parent": parent, "slot": f"s{slot:02}",
                       "q": panel[slot], "ranks": 8, "sft": stage,
                       "planned_final_flops": round(ref["archived_flops"]) + steps * batch * CONTEXT * FLOPS_D12})

    for parent, q in (("90", 16), ("60", 13), ("85", 14), ("85", 3)):
        for lr in (0.1, 0.2, 0.4, 0.8):
            add_sft("A", 1, parent, q, lr, 512, 148)
        for batch in (256, 128, 64):
            for lr in (0.2, 0.4):
                add_sft("A", 1 if batch == 128 else 2, parent, q, lr, batch, 148 * 512 // batch)
    for parent, q in (("90", 0), ("60", 8)):
        for batch, rates in ((512, (0.2, 0.8)), (128, (0.2, 0.4))):
            for lr in rates:
                add_sft("A", 2, parent, q, lr, batch, 148 * 512 // batch)
    for parent, q in (("90", 16), ("60", 13), ("85", 13)):
        add_sft("A", 1, parent, q, 0.8, 512, 148, micro=16, suffix="-legacy")
    for parent, q in (("90", 16), ("60", 13), ("85", 14)):
        add_sft("A", 2, parent, q, 0.8, 512, 148, suffix="-repeat")
    for parent, q in (("90", 16), ("60", 13)):
        add_sft("A", 2, parent, q, 0.4, 128, 592, suffix="-repeat")
        add_sft("A", 2, parent, q, 0.8, 128, 592)
        add_sft("A", 2, parent, q, 0.1, 64, 1184)

    for parent in SHORT:
        for q in (8, 11, 13, 14, 16):
            for lr in (0.2, 0.8):
                add_sft("B", 1 if q in (13, 14) else 2, parent, q, lr, 512, 400, micro=16)
        for q, lr in ((14, 0.1), (14, 0.4), (3, 0.4)):
            add_sft("B", 2, parent, q, lr, 512, 400, micro=16)
        add_sft("B", 2, parent, 14, 0.4, 256, 800, micro=16)
    for parent in ORIGINALS:
        for lr in (0.2, 0.8):
            add_sft("B", 1, parent, 14, lr, 512, 400, micro=16, lane="exploratory")

    def add_rl(parent, mode, wave, lane="strict"):
        math, code = {"math": (10, 0), "code": (0, 10), "balanced": (5, 5)}[mode]
        trials.append({"id": f"fp-c-{parent}-{mode}", "arm": "C", "wave": wave, "lane": lane,
                       "stage": "rl", "parent": parent, "ranks": 4,
                       "rl": {"math_tokens": math * 1_000_000, "code_tokens": code * 1_000_000, "save_every": 25}})

    for parent, mode, wave in (
        ("top3-sft-148", "math", 2), ("top3-sft-148", "code", 2), ("top3-sft-148", "balanced", 1),
        ("90-sft-100", "math", 2), ("60-sft-100", "code", 1), ("60-sft-100", "balanced", 2),
    ):
        add_rl(parent, mode, wave)
    for parent in ("90-sft-148", "60-sft-148"):
        add_rl(parent, "balanced", 3, lane="exploratory")

    code_paths = subprocess.check_output(
        ["git", "ls-files", "nanochat", "scripts", "tasks", "solvers", "configs/data"], cwd=ROOT, text=True
    ).splitlines()
    design = {
        "schema": 1, "budget": BUDGET, "seed": 42, "sources": SOURCES,
        "tokenizer": ablation["tokenizer"], "sft_fingerprints": ablation["sft_fingerprints"],
        "benchmark": ablation["benchmark"], "references": references, "trials": trials,
        "pending_jobs": {
            item["job"]: {"tag": item["tag"], "description": PENDING_JOBS[item["job"]],
                          "execution": item["artifacts"]["submission.json"]["argv"][-1]}
            for item in snapshot.values() if item["job"] in PENDING_JOBS
        },
        "source_sha256": {p: sha(ROOT / p) for p in
                          [*code_paths, "runs/final_phase_plan.py", "runs/final_phase_campaign.py",
                           "sft_filters.py", "overnight_filters.py", "pyproject.toml", "uv.lock"]},
    }
    for trial in trials:
        trial["recipe_id"] = identity({"trial": trial, "parent": references[trial["parent"]],
                                       "tokenizer": design["tokenizer"], "sft": design["sft_fingerprints"],
                                       "source": design["source_sha256"], "benchmark": design["benchmark"]})
    return {**design, "design_id": identity(design)}
