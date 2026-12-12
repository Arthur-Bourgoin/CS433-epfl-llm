"""Campaign-owned SFT payload retention after all required scoring succeeds."""
from pathlib import Path
import shutil

from filelock import Timeout

from scripts.experiment_checkpoints import CHECKPOINT_DIRS, load_completed, read_json, sha256
from scripts.run_experiment import archive_checkpoint_metadata, checkpoint_tag_lock, write_json
from .campaign import TERMINAL, checkpoint_ref, now, require
from .campaign_results import checkpoint_payload_retained, observations


def complete_artifacts(campaign, row):
    train = campaign.path / row["attempt_id"]
    score = campaign.path / row["scoring_attempt_id"]
    stages = row["scoring_stages"] or {}
    artifacts = (
        (train, ("checkpoint_meta.json", "train.log", "commands.json", "provenance.json")),
        (score, ("evaluation.json", "outputs.jsonl", "train.log", "commands.json", "provenance.json")),
    )
    sources = campaign.manifest["recipe"]["evaluation"].get("loss_sources")
    if sources:
        losses = row["domain_losses"] or {}
        if (stages.get("pretraining_domain_loss", {}).get("status") not in {"completed", "reused"}
                or stages.get("sft_domain_loss", {}).get("status") != "completed"
                or not isinstance(losses, dict)
                or any(not isinstance(losses.get(phase), dict) or losses[phase].keys() != sources.keys()
                       for phase in ("pretraining", "sft"))):
            return False
        try:
            saved_losses = read_json(score / "domain_losses.json")
            if not isinstance(saved_losses, dict) or saved_losses.get("stages") != losses:
                return False
        except (OSError, ValueError):
            return False
        artifacts += ((score, ("pretraining_domain_losses.json", "sft_domain_losses.json")),)
    return (stages.get("official_evaluation", {}).get("status") == "completed"
            and all(row.get(key) is not None for key in ("pretrain_exposure", "sft_exposure", "sft_calibration"))
            and all((directory / name).is_file() and (directory / name).stat().st_size
                    for directory, names in artifacts for name in names))


def protected_sft_attempts(campaign):
    active = {a["training_attempt_id"] for a in campaign.state["attempts"]
              if a["phase"] in {"sft", "eval"} and a["slurm_state"] not in TERMINAL}
    active.update(op.split(":", 1)[1] for op in campaign.state["requests"].values() if op.startswith("eval:"))
    return active


def discard_sft(campaign, base, row, rank):
    """Archive and remove exactly one owned SFT tag. Hold the campaign lock outside."""
    aid = row["attempt_id"]
    run_dir = campaign.path / aid
    result_path = run_dir / "results.json"
    payload = base / CHECKPOINT_DIRS["sft"] / aid
    tombstone = payload.with_name(f".campaign-pruned-{aid}")
    require(payload.parent.is_dir(), f"Checkpoint root is missing: {payload.parent}")

    with checkpoint_tag_lock(base, aid):
        result = read_json(result_path)
        record = result["checkpoint_retention"]["sft"]
        require(result["experiment_id"] == aid and result["mode"] == "sft"
                and record.get("created_by_experiment") is True
                and Path(record["directory"]) == payload, f"SFT checkpoint ownership differs for {aid}")
        status = record["status"]
        if status == "deleted":
            return False
        require(status in {"retained", "pruning"} and not payload.is_symlink() and not tombstone.is_symlink(),
                f"Unexpected SFT payload state for {aid}")
        step = campaign.manifest["recipe"]["sft"]["iterations"]
        archive = run_dir / "checkpoint_metadata" / "sft"
        present = payload.exists()
        if present:
            require(not tombstone.exists(), f"Unexpected existing cleanup directory {tombstone}")
            checkpoint = load_completed(base, checkpoint_ref(aid, "sft", step),
                                        campaign.state["freeze"]["tokenizer"])
            metadata = {p.name for pattern in ("meta_*.json", "runner_*.json") for p in payload.glob(pattern)}
            require(all(p.is_file() and not p.is_symlink() and (p.name in checkpoint.files or p.name in metadata)
                        for p in payload.iterdir()), f"Unrecognized file in checkpoint directory for {aid}")
            require(checkpoint.ledger == row["compute_ledger"] == result["compute_ledger"]
                    and read_json(run_dir / "checkpoint_meta.json") == checkpoint.meta,
                    f"Checkpoint and retained metadata differ for {aid}")
            archive = archive_checkpoint_metadata(checkpoint, run_dir, "sft")
            record.update(status="pruning", metadata_archive=str(archive), policy="campaign_top_k",
                          scoring_attempt_id=row["scoring_attempt_id"], score_pp=row["scores_pp"]["overall"],
                          rank_at_pruning=rank, pruning_started_at=now(),
                          archived_marker_sha256=sha256(archive / checkpoint.marker.name),
                          archived_meta_sha256=checkpoint.metadata_sha256)
            write_json(result_path, result)
        else:
            require(status == "pruning", f"Missing checkpoint payload without a pruning record for {aid}")

        # The intent and metadata are durable before the rename. A later pass may
        # finish removing this exact tombstone if the controller was interrupted.
        require(Path(record["metadata_archive"]) == archive
                and sha256(archive / f"runner_{step:06d}.json") == record["archived_marker_sha256"]
                and sha256(archive / f"meta_{step:06d}.json") == record["archived_meta_sha256"],
                f"Pruning archive could not be verified for {aid}")
        if present:
            payload.rename(tombstone)
        if tombstone.exists():
            shutil.rmtree(tombstone)
        record.update(status="deleted", deleted_at=now())
        write_json(result_path, result)
        return True


def maintain_retention(campaign, base, *, force=False):
    """Rank terminal observations and prune under the caller's campaign lock."""
    keep = campaign.settings["sft_top_k"]
    if campaign.state["reduced"] or keep is None:
        return {"policy": "keep_all", "deleted": [], "deferred": {}}
    require(campaign.state["freeze"], "Production preflight is required before pruning")
    terminal = [a["attempt_id"] for a in campaign.state["attempts"]
                if a["phase"] in {"sft", "eval"} and a["slurm_state"] == "COMPLETED"]
    previous = campaign.state.get("retention", {})
    if not force and terminal == previous.get("scoring_attempts") and not previous.get("pending"):
        return {**previous, "deleted": []}

    collected = observations(campaign)
    ranked = sorted(collected["observations"], key=lambda row: (-row["scores_pp"]["overall"],
                                                                row["logical_experiment_id"]))
    eligible = [row for row in ranked if complete_artifacts(campaign, row)]
    eligible_ids = {row["attempt_id"] for row in eligible}
    protected = protected_sft_attempts(campaign)
    summary = {"policy": "top_k", "top_k": keep, "scoring_attempts": terminal,
               "kept": [row["attempt_id"] for row in eligible[:keep]],
               "deleted": [], "deferred": {}, "pending": False}
    excluded_scoring = {x["attempt_id"] for x in collected["exclusions"]}
    for aid in sorted(set(terminal) & excluded_scoring):
        summary["deferred"][aid] = "Scoring completion does not yet have a compatible observation"
    for row in ranked:
        if row["attempt_id"] not in eligible_ids:
            summary["deferred"][row["attempt_id"]] = "Required scoring or training artifacts are incomplete"

    # Publish compatible observations before unlinking weights, then publish the
    # updated retention evidence from their original training results.
    observations_path = campaign.path / "observations.json"
    write_json(observations_path, collected)
    for rank, row in enumerate(eligible[keep:], start=keep + 1):
        aid = row["attempt_id"]
        if row["checkpoint_payload_retained"] is False:
            continue
        if aid in protected:
            summary["deferred"][aid] = "Active or queued checkpoint reuse"
            summary["pending"] = True
            continue
        try:
            if discard_sft(campaign, base, row, rank):
                summary["deleted"].append(aid)
        except (OSError, ValueError, KeyError, Timeout) as error:
            summary["deferred"][aid] = str(error)
            summary["pending"] = True
        training = read_json(campaign.path / aid / "results.json")
        row["checkpoint_retention"] = training.get("checkpoint_retention")
        row["checkpoint_payload_retained"] = checkpoint_payload_retained(training)
    write_json(observations_path, collected)
    campaign.state["retention"] = summary
    campaign.save()
    return summary
