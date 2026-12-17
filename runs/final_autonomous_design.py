"""Frozen initial design and validation for independently registered recipes."""
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path

from runs.final_phase_campaign import load_design, require
from runs.final_phase_plan import ABLATION, BUDGET, FINALS, FLOPS_D12, ROOT, identity, read, sha
from scripts.experiment_checkpoints import safe_name

INITIAL = ROOT / "configs/experiments/final_autonomous.json"
EXPANDED = ROOT / "configs/experiments/final_phase_expanded.json"
EXTRA_SOURCE = ("runs/final_autonomous.py", "runs/final_autonomous_design.py",
                "runs/final_autonomous_worker.py", "runs/final_autonomous_results.py")


def architecture_cost(architecture):
    from scripts.plan_budget import build_model

    require(architecture["context_length"] == 1024, "This campaign uses the T=1024 calibrated data")
    spec = {k: architecture[k] for k in ("depth", "aspect_ratio", "head_dim", "window_pattern")}
    model = build_model({**spec, "max_seq_len": architecture["context_length"]})
    require(model.config.n_embd == architecture["width"], "Architecture width does not match the model")
    return model.estimate_flops()


def check_sft(t, reference, flops):
    q, sft = t["q"], t["sft"]
    require(len(q) == 6 and all(0 <= x <= 1 for x in q)
            and math.isclose(math.fsum(q), 1, abs_tol=1e-8, rel_tol=0), "Invalid ordered six-source q")
    batch, micro, iterations = (sft[k] for k in ("batch_size", "device_batch_size", "iterations"))
    require(all(type(x) is int and x > 0 for x in (batch, micro, iterations))
            and batch % (micro * t["ranks"]) == 0 and sft["batch_tokens"] == batch * 1024,
            "Incompatible SFT batch or horizon")
    require(sft["repeat_to_iterations"] is True and sft["load_optimizer"] in (0, 1)
            and sft["save_every"] == -1 and math.isfinite(sft["pool_margin"]) and sft["pool_margin"] >= 1,
            "Require fixed SFT closure, declared optimizer loading and explicit checkpoint steps")
    opt = sft["optimization"]
    allowed = {"init_lr_frac", "warmup_ratio", "warmdown_ratio", "final_lr_frac",
               "embedding_lr", "unembedding_lr", "matrix_lr"}
    require(set(opt) <= allowed and all(math.isfinite(x) and x >= 0 for x in opt.values())
            and all(opt.get(k, 0) <= 1 for k in ("warmup_ratio", "warmdown_ratio", "final_lr_frac"))
            and opt.get("warmup_ratio", 0) + opt.get("warmdown_ratio", 0) <= 1
            and opt.get("init_lr_frac", 0) > 0, "Invalid SFT optimization parameters")
    saved = sft["save_steps"]
    require(saved == sorted(set(saved)) and all(type(x) is int and 0 < x < iterations for x in saved)
            and set(t.get("preferred_intermediate_evals", [])) <= set(saved), "Invalid intermediate steps")
    cost = round(reference["archived_flops"]) + iterations * sft["batch_tokens"] * flops
    require(t["lane"] == "exploratory" or cost <= BUDGET, "Strict SFT recipe exceeds the cap")
    return cost


def normalize(trial, design):
    """Compile scientific settings into a content-addressed execution recipe."""
    t = deepcopy(trial)
    require(safe_name(t["id"]).startswith("fp-") and len(t["id"]) <= 90, "Invalid campaign ID")
    stage = t["stage"]
    require(stage in {"sft", "rl", "base"} and t["lane"] in {"strict", "exploratory"}, "Invalid stage/lane")
    require(t["ranks"] == 8 if stage != "rl" else t["ranks"] in (4, 8), "Unsupported rank count")
    if stage == "base":
        from scripts.run_experiment import plan

        require(not t.get("parent") and t["lane"] == "strict", "PT starts from scratch inside the strict cap")
        cfg = plan(base_config(t, design))
        require(cfg["planned_compute"]["total_flops"] <= BUDGET, "PT alone exceeds B")
        t["flops_per_token"] = cfg["planned_compute"]["flops_per_token"]
        t["planned_final_flops"] = cfg["planned_compute"]["total_flops"]
        reference = None
    else:
        reference = design["references"][t["parent"]]
        flops = reference.get("flops_per_token", FLOPS_D12)
        require(reference["architecture"]["depth"] == 12 or "flops_per_token" in reference,
                "Non-d12 parents must bind the official per-token cost")
        t["flops_per_token"] = flops
        if stage == "sft":
            require(reference["source"] == "base", "SFT requires a verified base checkpoint")
            t["planned_final_flops"] = check_sft(t, reference, flops)
        else:
            from nanochat.rl import COST_PER_TOKEN
            require(reference["source"] == "sft" and flops == FLOPS_D12, "RL requires a verified d12 SFT policy")
            r = t["rl"]
            require(set(r) == {"math_tokens", "code_tokens", "save_every"}
                    and all(type(v) is int and v >= 0 for v in r.values())
                    and r["save_every"] > 0 and r["math_tokens"] + r["code_tokens"] > 0, "Invalid RL budgets")
            added = (r["math_tokens"] + r["code_tokens"]) * COST_PER_TOKEN * flops
            require(t["lane"] == "exploratory" or added <= .75 * (BUDGET - reference["archived_flops"]),
                    "Strict RL recipe lacks the requested headroom")
            t["planned_final_flops"] = reference["archived_flops"] + added
    science = {k: t[k] for k in ("stage", "ranks", "flops_per_token")}
    science.update({k: t[k] for k in ("q", "sft", "rl", "architecture", "pretraining") if k in t})
    t["recipe_id"] = identity({"science": science, "parent": reference, "seed": design["seed"],
                               "tokenizer": design["tokenizer"], "sft": design["sft_fingerprints"],
                               "pt": {k: design["pt_fingerprints"][k] for k in t.get("pretraining", {}).get("mixture", {})},
                               "suite": design["benchmark"],
                               "code": design["source_sha256"]})
    return t


def base_config(t, design):
    stage = deepcopy(t["pretraining"])
    aliases = stage["mixture"]
    require(set(aliases) <= design["pt_fingerprints"].keys()
            and all(math.isfinite(x) and x >= 0 for x in aliases.values())
            and math.isclose(math.fsum(aliases.values()), 1, abs_tol=1e-8, rel_tol=0),
            "Use frozen, prepared catalog PT sources")
    require(stage.get("scheduling_mode") == "capped_crop_compensated"
            and stage.get("save_every") == -1, "New PT uses capped compensation and terminal save")
    return {"mode": "pretrain", "experiment_id": t["id"], "output_tag": t["id"], "seed": design["seed"],
            "architecture": t["architecture"], "runtime": {"num_gpus": t["ranks"]}, "pretraining": stage,
            "evaluation": {"loss_sources": {"finemath": "finemath_joint64"},
                           "loss_tokens_per_source": 524288, "loss_device_batch_size": 4}}


def attempt_design(design, trial, output_id):
    """Preserve the recipe ID across retries, while binding each physical output."""
    summary = {k: deepcopy(v) for k, v in design.items() if k not in ("trials", "design_id")}
    needs = {"90-sft-148", "60-sft-148"}
    if trial.get("parent"):
        needs.add(trial["parent"])
    summary["references"] = {key: design["references"][key] for key in sorted(needs)}
    # Unrelated future PT aliases must not change an already reserved attempt.
    parents = trial["pretraining"]["mixture"] if trial["stage"] == "base" else {}
    summary["pt_fingerprints"] = {k: design["pt_fingerprints"][k] for k in parents}
    summary["trials"] = [{**trial, "id": output_id}]
    return {**summary, "design_id": identity(summary)}


def make_initial():
    original = load_design(EXPANDED)
    design = {k: deepcopy(v) for k, v in original.items() if k not in ("trials", "design_id")}
    design["supersedes"] = original["design_id"]
    design["source_sha256"].update({p: sha(ROOT / p) for p in EXTRA_SOURCE})
    design["pt_fingerprints"] = {}
    for row in read(ABLATION / "execution-snapshot.json"):
        result = row["artifacts"].get("results.json") or {}
        for term in (result.get("compute_ledger") or {}).get("stages", []):
            design["pt_fingerprints"].update(term.get("data", {}).get("pretrain", {}))
    design["pt_fingerprints"] = dict(sorted(design["pt_fingerprints"].items()))
    require(design["pt_fingerprints"], "No frozen pretraining data identities found")
    for ref in design["references"].values():
        arch = ref["architecture"]
        if arch["depth"] != 12:
            ref["flops_per_token"] = architecture_cost(arch)
    trials = deepcopy(original["trials"])
    for t in trials:
        t["id"] = t["id"].replace("fp-x-", "fp-o-", 1)
    panel = [r["q"] for r in read(FINALS / "design.json")["shared_panel"]]
    template = next(t["sft"] for t in trials if t["arm"] == "A")

    def add(arm, suffix, parent, q, steps, batch, lr, *, micro=8, when=None, **options):
        sft = {**template, "iterations": steps, "batch_size": batch, "batch_tokens": batch * 1024,
               "device_batch_size": micro, "load_optimizer": options.pop("load_optimizer", 1),
               "save_steps": [], "optimization": {**template["optimization"], "init_lr_frac": lr, **options}}
        trials.append({"id": f"fp-o-{arm.lower()}-{parent}-{suffix}", "arm": arm, "wave": 2, "stage": "sft",
                       "lane": "strict", "parent": parent, "q": q, "ranks": 8, "sft": sft,
                       **({"condition": when} if when else {})})

    for parent, q_slot in (("90", 16), ("60", 13), ("85", 13)):
        for lr in (.4, .8):
            add("A", f"warmup-lr{int(lr*100)}", parent, panel[q_slot], 148, 512, lr, warmup_ratio=.05)
            add("A", f"fresh-lr{int(lr*100)}", parent, panel[q_slot], 148, 512, lr, load_optimizer=0)
        for label, slot in (("winner", q_slot), ("common", 14)):
            for updates, batch in ((112, 512), (256, 256), (512, 128), (800, 64)):
                add("B", f"headroom-{label}-{updates}-b{batch}", parent, panel[slot], updates, batch, .4)

    global_rows = [t for t in trials if t.get("category") == "global" and t["parent"] == "90"
                   and t["sft"]["batch_size"] == 128 and t["slot"].endswith("-1")][:6]
    for parent in ("85", "60"):
        for t in global_rows:
            add("D", f"transfer-{t['slot']}", parent, t["q"], 592, 128, .4)
    for bg, background in (("meta", (5, 35, 47, 0, 10, 3)), ("magic", (5, 34, 10, 0, 48, 3))):
        for mbpp in (0, 10, 20, 35, 50, 60, 70):
            q = [mbpp / 100 if i == 3 else x * (100 - mbpp) / 10000 for i, x in enumerate(background)]
            # These full-batch dose responses on the original parent are exploratory.
            add("D", f"long-dose-{bg}-{mbpp}", "60", q, 800, 512, .4, micro=16)
            trials[-1]["lane"] = "exploratory"

    for parent, mode in (("90-sft-148", "math"), ("60-sft-148", "code"),
                         ("top3-sft-148", "balanced"), ("60-sft-100", "balanced")):
        for total in (10_000_000, 20_000_000):
            math_tokens = total if mode == "math" else total // 2 if mode == "balanced" else 0
            strict = parent == "top3-sft-148"
            trials.append({"id": f"fp-o-c-{parent}-{total}-{mode}", "arm": "C", "parent": parent,
                           "condition": "rl_signal", "wave": 2, "stage": "rl", "ranks": 4,
                           "lane": "strict" if strict else "exploratory",
                           "rl": {"math_tokens": math_tokens, "code_tokens": total - math_tokens, "save_every": 25}})
    for parent, slot in (("d14-q1", 16), ("d14-q2", 13)):
        for lr in (.2, .4, .8):
            add("F", f"lr{int(lr*100)}", parent, panel[slot], 100, 512, lr, micro=16, when="d14_fallback")
    design["trials"] = [normalize(t, design) for t in trials]
    require(Counter(t["arm"] for t in design["trials"]) == {"A": 84, "B": 130, "C": 14, "D": 66, "F": 6},
            "Unexpected initial counts")
    require(len({t["id"] for t in design["trials"]}) == len(trials), "Duplicate initial trial ID")
    return {**design, "design_id": identity(design)}


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=INITIAL)
    path = parser.parse_args().out
    design = make_initial()
    with path.open("x") as stream:
        json.dump(design, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
