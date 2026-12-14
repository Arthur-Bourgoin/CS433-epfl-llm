"""Replication-based variance estimates with configurable regularization."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import math

import numpy as np

from .regression import Variances


@dataclass(frozen=True)
class VariancePolicy:
    mode: str = "shrink"
    reference: Variances = Variances()
    child_prior_df: float = 0
    parent_prior_df: float = 0
    min_child_df: int = 4
    min_parent_df: int = 2
    min_child_variance: float = 0.01

    def __post_init__(self):
        if (self.mode not in {"fixed", "shrink"}
                or any(not math.isfinite(x) or x < 0 for x in (self.child_prior_df, self.parent_prior_df))
                or any(type(n) is not int or n < 1 for n in (self.min_child_df, self.min_parent_df))
                or not math.isfinite(self.min_child_variance) or self.min_child_variance <= 0):
            raise ValueError("Invalid replication variance policy")


def conditional_components(rows, metric):
    groups = defaultdict(list)
    for row in rows:
        key = (row["parent_attempt_id"], row["q_id"], row["seed"], row["recipe_id"])
        groups[key].append(row)
    result, incomplete = [], 0
    for (parent, qid, _, _), runs in groups.items():
        if not any(row["kind"] == "repeat" for row in runs):
            continue
        if len(runs) == 1:
            incomplete += 1
            continue
        df = len(runs) - 1
        scores = [row["scores_pp"][metric] for row in runs]
        raw = float(np.var(scores, ddof=1))
        result.append({"parent_attempt_id": parent, "q_id": qid, "anchor": runs[0].get("anchor"),
                       "n": len(runs), "df": df, "variance_pp2": raw})
    return result, incomplete


def matched_parent_components(rows, metric, child_variance, *, common_cells=()):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    common = set(common_cells) | {(row["p_id"], row["q_id"]) for row in rows if row["kind"] == "common"}
    for row in rows:
        key = row["p_id"], row["q_id"]
        if key in common and row["kind"] in {"common", "repeat"}:
            groups[key[0]][row["parent_attempt_id"]][key[1]].append(row["scores_pp"][metric])
        else:
            # Keep empty parent entries visible when no matched common q has completed.
            groups[key[0]][row["parent_attempt_id"]]
    result, unmatched = [], []
    for pid, parents in groups.items():
        if len(parents) < 2:
            continue
        qids = sorted(set.intersection(*(set(choices) for choices in parents.values())))
        if not qids:
            unmatched.append(pid)
            continue
        per_parent = []
        for parent, choices in parents.items():
            n = [len(choices[qid]) for qid in qids]
            score = float(np.mean([np.mean(choices[qid]) for qid in qids]))
            noise = child_variance * sum(1 / count for count in n) / len(qids)**2
            per_parent.append({"parent_attempt_id": parent, "mean_pp": score, "conditional_noise_pp2": noise,
                               "counts_per_q": n})
        measured = float(np.var([p["mean_pp"] for p in per_parent], ddof=1))
        correction = float(np.mean([p["conditional_noise_pp2"] for p in per_parent]))
        result.append({"p_id": pid, "matched_q_ids": qids, "df": len(parents) - 1,
                       "parents": per_parent, "uncorrected_pp2": measured, "sft_noise_correction_pp2": correction,
                       "variance_pp2": measured - correction})
    return result, unmatched


def summarize(components):
    df = sum(part["df"] for part in components)
    raw = sum(part["df"] * part["variance_pp2"] for part in components) / df if df else None
    return {"groups": len(components), "df": df, "raw_pp2": raw, "components": components}


def fit_variances(rows, policy=VariancePolicy(), metric="overall", *, common_cells=()):
    repeats, incomplete = conditional_components(rows, metric)
    child = summarize(repeats)
    child.update(incomplete_repeat_groups=incomplete,
                 relative_se_if_iid_normal=math.sqrt(2 / child["df"]) if child["df"] else None)
    for name in ("anchor", "parent_attempt_id"):
        groups = defaultdict(list)
        for component in repeats:
            groups[component[name] or "unlabeled"].append(component)
        child[f"by_{name}"] = {key: {k: v for k, v in summarize(group).items() if k != "components"}
                               for key, group in groups.items()}
    if policy.mode == "shrink" and child["df"] >= policy.min_child_df:
        child_value = max(policy.min_child_variance, (policy.child_prior_df * policy.reference.child +
                          child["df"] * child["raw_pp2"]) / (policy.child_prior_df + child["df"]))
        child["fit_source"] = "regularized_repeats" if policy.child_prior_df else "matched_repeats"
    else:
        child_value = policy.reference.child if policy.mode == "fixed" else max(
            policy.min_child_variance, policy.reference.child)
        child["fit_source"] = "fixed" if policy.mode == "fixed" else "configured_fallback"

    matches, unmatched = matched_parent_components(rows, metric, child_value, common_cells=common_cells)
    parent = summarize(matches)
    parent["replicated_p_without_common_q"] = unmatched
    if policy.mode == "shrink" and parent["df"] >= policy.min_parent_df:
        parent_value = max(0., (policy.parent_prior_df * policy.reference.parent +
                           parent["df"] * parent["raw_pp2"]) / (policy.parent_prior_df + parent["df"]))
        parent["fit_source"] = "regularized_matched_parents" if policy.parent_prior_df else "matched_parents"
    else:
        parent_value = policy.reference.parent
        parent["fit_source"] = "fixed" if policy.mode == "fixed" else "configured_fallback"
    return Variances(parent_value, child_value), {"policy": asdict(policy), "parent": parent, "child": child,
                                                  "estimated_pp2": {"parent": parent_value, "child": child_value}}
