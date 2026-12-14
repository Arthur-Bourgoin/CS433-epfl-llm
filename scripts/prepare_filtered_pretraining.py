"""Verify archived FineWeb scores, then call the official catalog preparation pipeline."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from mixture_optimization.design import ROOT, digest
from mixture_optimization.pretraining_filters import set_fineweb_decisions
from nanochat.common import get_base_dir
from scripts.experiment_checkpoints import read_json, safe_name, sha256


FINEWEB_FILTER = "mixture_optimization.pretraining_filters:fineweb_edu"


def load_decisions(score_root, base, study, threshold):
    raw = base / "raw/HuggingFaceFW--fineweb/sample-10BT/train"
    decisions, snapshots = {}, {}
    for group in study["groups"]:
        for shard in group["raw_shards"]:
            path = raw / shard["name"]
            if not path.is_file() or path.stat().st_size != shard["bytes"] or sha256(path) != shard["sha256"]:
                raise ValueError(f"Raw FineWeb shard does not match the scored bytes: {path}")
        for partition, expected in enumerate(group["partitions"]):
            relative = f"{group['name']}/part-{partition}.sqlite"
            path = (score_root / relative).resolve(strict=True)
            snapshot_hash = sha256(path)
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
                identity = json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
                if digest(identity) != expected["identity_sha256"] or db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError(f"Invalid score snapshot or identity: {path}")
                rows = 0
                for key, score in db.execute("SELECT hash, score FROM scores"):
                    if not math.isfinite(score) or int(key[:16], 16) % len(group["partitions"]) != partition:
                        raise ValueError(f"Invalid score or partition: {path}")
                    decisions.setdefault(bytes.fromhex(key), score >= threshold)
                    rows += 1
                if rows != expected["documents"]:
                    raise ValueError(f"Incomplete score snapshot: {path}")
            if sha256(path) != snapshot_hash:
                raise ValueError(f"Score snapshot changed during verification: {path}")
            snapshots[relative] = snapshot_hash
    if len(decisions) != study["unique_documents"]:
        raise ValueError("FineWeb score counts disagree with the archived distribution")
    expected_kept = study["raw_threshold_counts"].get(str(float(threshold)))
    if expected_kept is not None and sum(decisions.values()) != expected_kept:
        raise ValueError("FineWeb threshold count disagrees with the archived distribution")
    return decisions, snapshots


def prepare(config, alias, score_root, workers):
    from mixture_optimization.campaign_inputs import verify_filter_spec
    from scripts.prepare_data import build_config

    spec = config["pretrain"][safe_name(alias)]
    if spec["registry"] != "fineweb" or spec["filter"] != FINEWEB_FILTER:
        raise ValueError("Select the campaign's FineWeb-Edu alias")
    provenance = verify_filter_spec(spec)
    study = read_json(ROOT / provenance["score_study"])
    threshold = provenance["raw_threshold"]
    if (type(threshold) not in (int, float) or not math.isfinite(threshold)
            or sum(len(g["raw_shards"]) for g in study["groups"]) != spec["num_shards"]):
        raise ValueError("Invalid threshold or shard count for the selected FineWeb study")
    if spec["data_flops"] != study["data_flops"]:
        raise ValueError("FineWeb data_flops disagrees with the archived scoring run")
    base = Path(get_base_dir())
    decisions, snapshots = load_decisions(score_root, base, study, threshold)
    filtered = {**spec, "notes": {**spec["notes"], "score_snapshots": snapshots}}
    manifest_path = base / "data" / alias / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path)["spec"] != filtered:
        raise ValueError(f"Use a fresh alias for this filter or score snapshot: {alias}")
    set_fineweb_decisions(decisions)
    try:
        return build_config({"pretrain": {alias: filtered}}, num_workers=workers)["pretrain", alias]
    finally:
        set_fineweb_decisions(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--scores", type=Path, required=True, help="Root containing joint8-p8 and remaining7-p8")
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    manifest = prepare(read_json(args.config), args.alias, args.scores, args.num_workers)
    print(f"{args.alias}: {manifest['counts']} {manifest['fingerprint']}")


if __name__ == "__main__":
    main()
