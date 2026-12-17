"""Approved expansion of the final campaign, built without changing the prior snapshot."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from mixture_optimization.sampling import Maximin, simplex_key
from runs.final_phase_campaign import collect, load_design
from runs.final_phase_plan import BUDGET, FINALS, FLOPS_D12, ORIGINALS, RESULTS, ROOT, SHORT, identity, read, sha

DEFAULT = ROOT / "configs/experiments/final_phase_expanded.json"
PREVIOUS = ROOT / "configs/experiments/final_phase.json"
HISTORY = (
    "stage1_campaign/observations.json",
    "overnight_controlled/reference-campaign/observations.json",
    "final_sft_exploration/observations.json",
)

# Source order: GSM8K, TinyGSM, MetaMathQA, MBPP, Magicoder, SmolTalk.
# Each centre defines a plausible family. The support and plausible deviations
# are specified independently of historical scores or a historical optimum.
CENTRES = {
    "math-and-mbpp": (4, 17, 47, 27, 4, 1),
    "math-without-mbpp": (6, 32, 54, 0, 7, 1),
    "tiny-metamath-mbpp": (3, 32, 33, 25, 6, 1),
    "tiny-and-magicoder": (3, 46, 10, 10, 30, 1),
    "metamath-and-magicoder": (2, 14, 38, 6, 38, 2),
    "mbpp-and-magicoder": (2, 17, 12, 38, 29, 2),
    "gsm8k-complement": (15, 20, 32, 17, 14, 2),
    "smoltalk-complement": (4, 22, 38, 15, 12, 9),
}


def history_rows(sources):
    """Use archive geometry, deduplicating repeated attempts and carried-forward rows."""
    seen, archives = {}, {}
    for filename in HISTORY:
        path = RESULTS / filename
        data = read(path)
        if isinstance(data, dict):
            if tuple(data["source_order"]["sft"]) != tuple(sources):
                raise ValueError(f"Different historical source ordering: {filename}")
            rows = data["observations"]
        else:
            rows = [r for r in data if r["status"] == "completed" and r["benchmarks"]]
        for row in rows:
            q = tuple(row["q"])
            if len(q) != 6 or not np.isclose(sum(q), 1.0, atol=1e-8, rtol=0):
                raise ValueError(f"Invalid historical q in {filename}")
            seen.setdefault(simplex_key(q), q)
        archives[filename] = {"observations": len(rows), "sha256": sha(path)}
    return np.array(list(seen.values())), archives


def global_panel(history):
    """Select plausible, novel integer-percentage mixtures within each family."""
    rng = np.random.default_rng(43320261217)
    points, labels = [], []
    for family, centre in CENTRES.items():
        centre = np.asarray(centre)
        support = centre > 0
        local = set()
        for draw in rng.dirichlet(1 + .38 * centre[support], size=1800):
            q = np.zeros(6, dtype=int)
            q[support] = rng.multinomial(100, draw)
            if (np.max(abs(q - centre)) > 13 or q[0] > 22 or q[5] > 14
                    or q[3] > 55 or (centre[3] > 0 and not q[3])):
                continue
            local.add(tuple(q / 100))
        points.extend(sorted(local))
        labels.extend([family] * len(local))
    candidates = np.asarray(points)
    labels = np.asarray(labels)
    selector = Maximin(candidates)
    # A previous observation contributes to coverage, not to the score prediction
    # or the allocation of family quotas. Distances are squared Euclidean.
    for q in history:
        d = candidates - q
        np.minimum(selector.nearest, np.einsum("ij,ij->i", d, d), out=selector.nearest)
    selected = []
    for turn in (1, 2):
        for family in CENTRES:
            index = selector.choose((labels == family) & (selector.nearest > 1e-12))
            q = candidates[index]
            selected.append((f"{family}-{turn}", q.tolist(), round(float(np.linalg.norm(history - q, axis=1).min()), 6)))
    return selected


def make_expanded():
    old = load_design(PREVIOUS)
    design = {k: deepcopy(v) for k, v in old.items() if k not in ("design_id", "trials")}
    history, archives = history_rows(design["sources"])
    design["supersedes"] = old["design_id"]
    design["archive_geometry"] = {"unique_q": len(history), "archives": archives}
    design["reserved"] = {"mixture_adaptive": 10, "mixture_confirmation": 6,
                          "compliant_conversion": 14, "d14_fallback": 6}
    design["source_sha256"].update({
        p: sha(ROOT / p) for p in ("runs/final_phase_expanded.py", "runs/final_phase_slurm.py",
                                    "mixture_optimization/sampling.py", "mixture_optimization/regression.py",
                                    "mixture_optimization/features.py", "mixture_optimization/design.py",
                                    "mixture_optimization/campaign_slurm.py")
    })
    qslots = [entry["q"] for entry in read(FINALS / "design.json")["shared_panel"]]
    history_keys = {simplex_key(q) for q in history}
    trials = []
    stage_template = next(t["sft"] for t in old["trials"] if t["arm"] == "A")

    def historical_q(slot):
        return qslots[slot], f"s{slot:02}"

    def add(arm, parent, mixture, rate, updates, batch=512, micro=16, wave=2, probes=(), **evidence):
        q, label = mixture
        ref = design["references"][parent]
        cost = round(ref["archived_flops"]) + updates * batch * 1024 * FLOPS_D12
        legal = (BUDGET - round(ref["archived_flops"])) // (batch * 1024 * FLOPS_D12)
        saved = sorted({s for s in probes if 0 < s < updates})
        stage = {**stage_template, "iterations": updates, "batch_size": batch, "batch_tokens": batch * 1024,
                 "device_batch_size": micro, "save_steps": saved,
                 "optimization": {**stage_template["optimization"], "init_lr_frac": rate}}
        trials.append({"id": f"fp-x-{arm.lower()}-{parent}-{label}-lr{round(rate * 100):02}-b{batch}-n{updates}",
                       "arm": arm, "parent": parent, "slot": label, "q": q, "wave": wave, "stage": "sft",
                       "ranks": 8, "lane": "strict" if cost <= BUDGET else "exploratory",
                       "planned_final_flops": cost, "strict_step_cap": legal,
                       "preferred_intermediate_evals": saved, "sft": stage, **evidence})

    for old_trial in old["trials"]:
        if old_trial["arm"] == "A":
            trial = deepcopy(old_trial)
            trial["id"] = trial["id"].replace("fp-a-", "fp-x-a-", 1)
            if trial["id"] in {"fp-x-a-90-q16-lr80-b128", "fp-x-a-60-q13-lr80-b128"}:
                trial["wave"] = 1
            trials.append(trial)
    winners = {"90": 16, "60": 13, "85": 13}
    for parent in ("90", "60"):
        for batch in (512, 256, 128, 64):
            add("A", parent, historical_q(winners[parent]), 1.2, 75776 // batch, batch, 8,
                wave=1 if batch in (512, 128) else 2)
        for batch in (256, 64):
            add("A", parent, historical_q(winners[parent]), .8, 75776 // batch, batch, 8)

    for parent in SHORT:
        ref = design["references"][parent]
        cap = (BUDGET - round(ref["archived_flops"])) // (524288 * FLOPS_D12)
        for slot in (8, 13, 14, 16):
            for lr in (.2, .8):
                add("B", parent, historical_q(slot), lr, 400, wave=1 if slot in (13, 14) else 2)
        add("B", parent, historical_q(11), .4, 400)
        add("B", parent, historical_q(14), .4, 400, wave=1)
        for updates in (800, 1200, cap):
            early = (parent, updates) in (("90-6654", 1200), ("60-6802", 800))
            add("B", parent, historical_q(14), .4, updates, wave=1 if early else 2,
                probes=(400, cap) if early else (cap,))
        add("B", parent, historical_q(14), .4, 800, batch=256)

    for parent, winner in winners.items():
        for updates in (400, 800, 1200):
            for slot, lr in ((14, .2), (14, .4), (14, .8), (winner, .4)):
                early = parent in ("90", "60") and lr == .4 and (slot == winner or updates in (400, 1200))
                probes = (148, 400) if early and updates >= 800 else (148,) if early else ()
                add("B", parent, historical_q(slot), lr, updates, wave=1 if early else 2, probes=probes)

    for i, (name, q, distance) in enumerate(global_panel(history)):
        parent = "90" if i < 12 else "60"
        add("D", parent, (q, f"global-{name}"), .4, 592, batch=128, micro=8,
            wave=1, category="global", historical_nearest_l2=distance)
        if i in (0, 1, 2, 3, 4, 5):
            add("D", "90", (q, f"global-{name}"), .4, 800, wave=1,
                probes=(148, 400) if i in (0, 1) else (),
                category="global", historical_nearest_l2=distance)

    def interaction(name, index, parent, q, *, updates=592, batch=128, high_priority=False):
        add("D", parent, ([v / 100 for v in q], f"{name}-{index}"), .4, updates, batch,
            micro=8 if batch == 128 else 16, wave=1 if high_priority else 2, category="interaction",
            contrast=name, historically_seen=simplex_key([v / 100 for v in q]) in history_keys)

    for i, (mbpp, meta) in enumerate((b, m) for b in (10, 35) for m in (15, 35)):
        interaction("mbpp-by-metamath", i, "90", (4, 79 - mbpp - meta, meta, mbpp, 15, 2), high_priority=True)
    for i, (tiny, meta) in enumerate((t, m) for t in (18, 34) for m in (12, 30)):
        interaction("tinygsm-by-metamath", i, "60", (2, tiny, meta, 25, 70 - tiny - meta, 3))
    for i, (mbpp, background) in enumerate(
        (b, z) for b in (0, 25, 50) for z in ((5, 35, 47, 0, 10, 3), (5, 34, 10, 0, 48, 3))
    ):
        q = tuple(mbpp if j == 3 else x * (100 - mbpp) / 100 for j, x in enumerate(background))
        interaction("mbpp-by-background", i, "85-6654", q, updates=400, batch=512, high_priority=True)
    for i, (gsm, smol) in enumerate((g, s) for g in (2, 8) for s in (2, 8)):
        interaction("gsm8k-by-smoltalk", i, "90", (gsm, 27 - gsm - smol, 30, 25, 18, smol))

    for parent, label, math, code in (
        ("90-sft-148", "balanced", 2_500_000, 2_500_000), ("60-sft-148", "balanced", 2_500_000, 2_500_000),
        ("top3-sft-148", "balanced", 2_500_000, 2_500_000), ("60-sft-100", "code", 0, 5_000_000),
        ("90-sft-148", "math", 5_000_000, 0), ("60-sft-148", "code", 0, 5_000_000),
    ):
        trials.append({"id": f"fp-x-c-{parent}-{label}-5m", "arm": "C", "stage": "rl", "wave": 1,
                       "lane": "exploratory" if parent in ("90-sft-148", "60-sft-148") else "strict",
                       "parent": parent, "ranks": 4,
                       "rl": {"math_tokens": math, "code_tokens": code, "save_every": 25}})

    design["trials"] = trials
    for trial in trials:
        trial.pop("recipe_id", None)
        trial["recipe_id"] = identity({"trial": trial, "parent": design["references"][trial["parent"]],
                                       "tokenizer": design["tokenizer"], "sft": design["sft_fingerprints"],
                                       "source": design["source_sha256"], "benchmark": design["benchmark"]})
    return {**design, "design_id": identity(design)}


def regime(trial):
    sft = trial["sft"]
    # Include the complete optimizer settings and the physical microbatch.
    return identity({k: sft[k] for k in ("iterations", "batch_size", "device_batch_size",
                                          "optimization", "pool_margin", "load_optimizer",
                                          "repeat_to_iterations")})


def adaptive_review(design, collected):
    """Offer matched-regime candidates after validated new scores arrive."""
    from mixture_optimization.regression import Variances, fit_model

    groups, all_scheduled = defaultdict(list), defaultdict(list)
    by_id = {t["id"]: t for t in design["trials"]}
    for trial in by_id.values():
        if trial["stage"] == "sft":
            all_scheduled[regime(trial)].append(trial)

    scored = set()
    for row in collected["evaluations"]:
        trial = by_id[row["trial"]]
        if (trial["stage"] != "sft" or row["status"] != "completed" or trial["id"] in scored
                or row["step"] != trial["sft"]["iterations"]):
            continue
        scored.add(trial["id"])
        groups[regime(trial)].append((trial, 100 * row["score"]["final_score"]))

    review = []
    for key, scored_rows in groups.items():
        parents = {t["parent"] for t, _ in scored_rows}
        unique = len({simplex_key(t["q"]) for t, _ in scored_rows})
        summary = {"regime": key, "sft": scored_rows[0][0]["sft"], "unique_mixtures": unique,
                   "observations": len(scored_rows), "recommendations": []}
        review.append(summary)
        if unique < 12:
            continue
        references = design["references"]
        q = [t["q"] for t, _ in scored_rows]
        p = [references[t["parent"]]["p"] for t, _ in scored_rows]
        ids = [t["parent"] for t, _ in scored_rows]
        # Fixed conservative variance until new exact replicates can estimate it.
        kwargs = {"variances": Variances(parent=1.0, child=2.7)}
        linear, _ = fit_model(p, q, [v for _, v in scored_rows], ids, model="linear", **kwargs)
        quadratic, _ = fit_model(p, q, [v for _, v in scored_rows], ids, model="separable", **kwargs)
        for parent in sorted(parents):
            training = [t for t in all_scheduled[key] if t["parent"] == parent]
            already = {simplex_key(t["q"]) for t in training}
            vectors = {}
            # Take promising families from *new* observations only. Transfer
            # them across a matched parent and try modest source exchanges.
            leaders = sorted(scored_rows, key=lambda x: -x[1])[:8]
            for origin, _ in leaders:
                base = np.array(origin["q"])
                vectors.setdefault(simplex_key(base), (base, origin["id"], "transfer"))
                for donor in (1, 2, 3, 4):
                    for receiver in (1, 2, 3, 4):
                        if donor == receiver or base[donor] < .08:
                            continue
                        proposal = base.copy()
                        proposal[donor] -= .08
                        proposal[receiver] += .08
                        vectors.setdefault(simplex_key(proposal), (proposal, origin["id"], "source-exchange"))
            eligible = [v for k, v in vectors.items() if k not in already]
            if not eligible:
                continue
            points = np.array([v[0] for v in eligible])
            p_ref = references[parent]["p"]
            values = [model.predict(p_ref, points, mode="parent_mean", parent_attempt_id=parent)
                      for model in (linear, quadratic)]
            # Sensitivity to model form is explicit. Ranking uses the lower of
            # both means and mildly favors uncertainty for the adaptive screen.
            priority = np.minimum(values[0][0], values[1][0]) + .25 * np.sqrt(values[1][1])
            for i in np.argsort(-priority, kind="stable")[:4]:
                point, origin, kind = eligible[i]
                summary["recommendations"].append({
                    "parent": parent, "q": point.tolist(), "origin": origin, "kind": kind,
                    "linear_mean_pp": round(float(values[0][0][i]), 3),
                    "quadratic_mean_pp": round(float(values[1][0][i]), 3),
                    "quadratic_sd_pp": round(float(np.sqrt(values[1][1][i])), 3),
                    "acquisition": round(float(priority[i]), 3),
                })
    return {"design_id": design["design_id"], "new_validated_finals": len(scored),
            "regimes": review, "reserved": design["reserved"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--review", type=Path, metavar="EXECUTION_DIRECTORY")
    args = parser.parse_args()
    if args.review:
        design = load_design(args.output)
        print(json.dumps(adaptive_review(design, collect(design, args.review.resolve())), indent=2))
        return
    design = make_expanded()
    with args.output.open("x") as stream:
        json.dump(design, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(Counter(t["arm"] for t in design["trials"]))


if __name__ == "__main__":
    main()
