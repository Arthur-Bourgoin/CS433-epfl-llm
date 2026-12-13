"""Deterministic, explicitly synthetic Task B-shaped input for the CPU demonstration."""
import json

import numpy as np

from .campaign import DEFAULT_MANIFEST, attempt_id
from .campaign_inputs import SUBSETS
from .design import digest


def synthetic_snapshot(seed=4332026):
    manifest = json.loads(DEFAULT_MANIFEST.read_bytes())
    recipe, campaign = manifest["recipe"], manifest["campaign_id"]
    rng = np.random.default_rng(seed)
    parents = {row["parent_id"]: row for row in manifest["parents"]}
    mixtures = {row["q_id"]: row for row in manifest["sft_mixtures"]}
    shifts = {parent: rng.normal(0, np.sqrt(.245)) for parent in parents}
    identity = {"campaign_id": campaign, "design_id": manifest["design_id"], "source_order": manifest["source_order"]}
    completed = {"slurm_state": "COMPLETED", "runner_status": "completed"}
    snapshot = {"schema_version": 1, **identity, "synthetic": True, "score_units": "percentage_points",
                "observations": [], "attempts": [], "exclusions": [], "reduced_pilot_observations": []}
    for parent in parents:
        parent_tag = attempt_id(campaign, parent, 1)
        snapshot["attempts"].append({"attempt_id": parent_tag, "logical_id": parent,
                                     "training_attempt_id": parent_tag, "phase": "pretrain", **completed})
    for child in manifest["children"]:
        parent = child["parent_id"]
        logical = child["experiment_id"]
        parent_tag, child_tag = (attempt_id(campaign, item, 1) for item in (parent, logical))
        p, q = parents[parent]["p"], child["q"]
        signal = 36 + 3*p[0] - 3*p[1]**2 + 5*q[0] - 4*q[3]**2 + 12*p[1]*q[4] - 7*p[0]*q[2]
        score = float(signal + shifts[parent] + rng.normal(0, np.sqrt(.538)))
        subset_scores = dict(zip(SUBSETS, (score - 1.5, score + .5, score + 1.5, score - .5)))
        snapshot["attempts"].append({"attempt_id": child_tag, "logical_id": logical, "training_attempt_id": child_tag,
                                     "parent_attempt_id": parent_tag, "phase": "sft", **completed})
        parent_step, child_step = (recipe[k]["iterations"] for k in ("pretraining", "sft"))
        parent_uid = digest(parent_tag)
        ledger = {"stages": [{"uid": parent_uid, "model_tag": parent_tag, "stage": "base_train", "step": parent_step,
                              "tokens": recipe["pretraining"]["planned_tokens"], "flops": recipe["pretraining"]["planned_flops"]},
                             {"uid": digest(child_tag), "model_tag": child_tag, "stage": "sft", "step": child_step,
                              "tokens": recipe["sft"]["planned_tokens"], "flops": recipe["sft"]["planned_flops"],
                              "parent": f"base:{parent_tag}:{parent_step}"}]}
        parent_ref = {"source": "base", "experiment_id": parent_tag, "tag": parent_tag, "step": parent_step,
                      "metadata_sha256": digest(parent_tag + "-meta"), "stage_uids": [parent_uid],
                      "training_world_size": recipe["runtime"]["num_gpus"]}
        row = {k: child[k] for k in ("parent_id", "p_id", "q_id", "kind", "repeat_of", "repetition_index", "tranche")}
        row.update(campaign_id=campaign, design_id=manifest["design_id"], stage=1, round=0,
                   batch_id=manifest["design_id"], logical_experiment_id=logical, data_id="synthetic-stage1",
                   recipe_id=digest(recipe), seed=child["training_seed"], p=p, q=q,
                   attempt_id=child_tag, scoring_attempt_id=child_tag, parent_attempt_id=parent_tag,
                   parent_checkpoint=parent_ref, compute_ledger=ledger, scores_pp={"overall": score, **subset_scores},
                   checkpoint_payload_retained=None, anchor=mixtures[child["q_id"]].get("anchor"),
                   stratum=mixtures[child["q_id"]].get("stratum"),
                   benchmark_settings={"suite": recipe["evaluation"]["suite"], "batch_size": recipe["evaluation"]["batch_size"],
                                       "suite_fingerprints": {"synthetic": "synthetic"}},
                   tokenizer_fingerprints={"synthetic": "synthetic"},
                   stages={"sft": {"status": "completed"}},
                   scoring_stages={"official_evaluation": {"status": "completed"}})
        snapshot["observations"].append(row)
    return snapshot
