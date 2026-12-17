"""Prepare and verify the selected recipe's inputs using the official catalog pipeline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import is_zipfile

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "configs/submission"
BUDGET = 3_000_000_000_000_000_000


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference():
    return load(SUBMISSION / "reference.json")


def recipe():
    return reference()["recipe"]


def config():
    return load(ROOT / "configs/data/submission.json")


def verify_files(root, files):
    for name, digest in files.items():
        path = root / name
        require(path.is_file() and sha256(path) == digest, f"Missing or mismatched file: {path}")


def check_code():
    ref = reference()
    verify_files(ROOT, ref["protected_sha256"])
    verify_files(ROOT, ref["campaign_code_sha256"])
    spec = config()["pretrain"]["overnight_finemath_25"]
    verify_files(ROOT, {"overnight_filters.py": spec["notes"]["filter_provenance"]["implementation_sha256"]})
    spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    require(spec_hash == ref["finemath"]["spec_sha256"], "FineMath spec drift")
    require(list(config()["sft"]) == ref["source_order"], "SFT configuration order changed")


def raw_path(base, registry):
    from scripts.prepare_data import SOURCES
    source = SOURCES[registry]
    return base / "raw" / source["repo"].replace("/", "--") / source["config"] / source["split"]


def native_decisions(paths, threshold):
    """Match the original loader: first observed score for each exact UTF-8 text."""
    import pyarrow.parquet as pq

    decisions = {}
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text", "score"]):
            for row in batch.to_pylist():
                key = hashlib.sha256(row["text"].encode("utf-8")).digest()
                decisions.setdefault(key, row["score"] >= threshold)
    return decisions


def prepare_pt(base, alias):
    import overnight_filters
    from nanochat.datapipe import build_source
    from scripts.prepare_data import check_catalog, pretrain_parts

    spec = config()["pretrain"][alias]
    check_catalog("pretrain", alias, spec)
    # Fetch and order using the official catalog interface, then fail before
    # preparation if a mutable upstream listing serves different shard bytes.
    parts, formatter = pretrain_parts(alias, spec, num_workers=8)
    ref = reference()
    expected = ref["raw_shards"][alias]
    require(len(parts) == len(expected), f"Unexpected shard count for {alias}")
    raw = raw_path(base, spec["registry"])
    verify_files(raw, {x["file"]: x["sha256"] for x in expected})
    if alias == "overnight_finemath_25":
        require([descriptor for descriptor, _ in parts] == ref["finemath"]["inputs"], "FineMath catalog input order changed")
        threshold = spec["notes"]["filter_provenance"]["raw_threshold"]
        overnight_filters.DECISIONS = native_decisions([raw / row["file"] for row in expected], threshold)
    try:
        built = build_source(alias, "pretrain", spec, parts, formatter, ["data/val"], num_workers=8)
    finally:
        overnight_filters.DECISIONS = None
    if alias != "fineweb":
        expected_fp = ref["recipe"]["compute_ledger"]["stages"][0]["data"]["pretrain"][alias]
        require(built["fingerprint"] == expected_fp, f"Prepared fingerprint mismatch for {alias}")


def match_manifest(name, kind, expected, manifest):
    spec = config()[kind][name]
    require(manifest and manifest["name"] == name and manifest["kind"] == kind
            and manifest["fingerprint"] == expected and manifest["spec"] == spec,
            f"Missing or mismatched prepared manifest: {kind}/{name}")
    require(manifest["data_flops"] == 0, f"Unexpected declared selection compute: {name}")


def check_data(base):
    from nanochat.datapipe import PIPELINE_VERSION, content_sha256, read_manifest, source_root

    ref = reference()
    verify_files(base / "tokenizer", ref["tokenizer_sha256"])
    for stage in ref["recipe"]["compute_ledger"]["stages"]:
        for kind, sources in stage["data"].items():
            for name, expected_fingerprint in sources.items():
                manifest = read_manifest(name, kind)
                match_manifest(name, kind, expected_fingerprint, manifest)
                root = Path(source_root(name, kind))
                outputs = manifest["outputs"]
                require(manifest["pipeline_version"] == PIPELINE_VERSION, f"Pipeline version mismatch: {name}")
                fingerprint_fields = {"spec": manifest["spec"], "version": PIPELINE_VERSION,
                                      "outputs": [(o["file"], o["content_sha256"]) for o in outputs]}
                fingerprint = hashlib.sha256(json.dumps(fingerprint_fields, sort_keys=True).encode()).hexdigest()
                require(fingerprint == expected_fingerprint,
                        f"Manifest contents do not match the recorded fingerprint: {name}")
                if kind == "pretrain":
                    shard_files = {file.relative_to(root).as_posix() for file in root.glob("*/*.parquet")}
                    require(shard_files == {o["file"] for o in outputs}, f"Unexpected prepared shards: {name}")
                for output in outputs:
                    file = root / output["file"]
                    require(file.is_file() and content_sha256(str(file)) == output["content_sha256"],
                            f"Missing or mismatched prepared data file: {file}")
                if kind == "sft":
                    training = next(o for o in outputs if o["file"] == "train.jsonl")
                    require(training["content_sha256"] == ref["sft_training_files"][name],
                            f"Archived SFT training SHA-256 mismatch: {name}")


def check_selected(base, checkpoint_dir=None):
    check_code()
    check_data(base)
    ref = reference()["model"]
    tag, step = ref["spec"].split(":")[1:]
    meta_name = f"meta_{int(step):06}.json"
    model_name = f"model_{int(step):06}.pt"
    checkpoint_dir = checkpoint_dir or base / "chatsft_checkpoints" / tag
    verify_files(checkpoint_dir, {model_name: ref["model_sha256"], meta_name: ref["metadata_sha256"]})
    require(is_zipfile(checkpoint_dir / model_name), "Incomplete selected checkpoint archive")
    check_ledger(load(checkpoint_dir / meta_name)["compute_ledger"])


def check_ledger(ledger):
    stages = ledger["stages"]
    want = recipe()["compute_ledger"]
    kinds = [stage["stage"] for stage in stages]
    require(kinds == ["base_train", "sft"] and stages[0]["init_from"] is None, "Unexpected model lineage")
    for stage, expected in zip(stages, want["stages"]):
        for field in ("step", "tokens", "flops", "data", "mixture"):
            require(stage.get(field) == expected.get(field), f"Unexpected {stage['stage']} ledger field: {field}")
    require(stages[1]["parent"] == f"base:{stages[0]['model_tag']}:{stages[0]['step']}",
            "SFT ledger does not point to the PT stage in the package")
    require(len({s["uid"] for s in stages}) == len(stages), "Duplicate stage UID")
    total = sum(stage["flops"] for stage in stages)
    require(math.isclose(ledger["train_flops"], total, rel_tol=1e-14)
            and ledger["train_flops"] <= BUDGET, "Invalid or over-budget training ledger")


def check_package(path, *, selected=False):
    require(set(p.name for p in path.iterdir()) == {
        "policy", "experiment.sh", "data_manifest.json", "data_card.json", "submission.json"
    }, "Unexpected package root files")
    descriptor = load(path / "submission.json")
    require(descriptor == {"models": {"policy": "policy"}, "runner": "experiment.sh",
            "data_manifest": "data_manifest.json", "data_card": "data_card.json"}, "Invalid submission descriptor")
    policy = path / "policy"
    require({p.name for p in policy.iterdir()} == {"model_000296.pt", "meta_000296.json", "tokenizer"},
            "Expected one model and metadata at step 296")
    require({p.name for p in (policy / "tokenizer").iterdir()} == set(reference()["tokenizer_sha256"]),
            "Unexpected files in packaged tokenizer")
    verify_files(policy / "tokenizer", reference()["tokenizer_sha256"])
    verify_files(path, {"experiment.sh": sha256(ROOT / "runs/experiment.sh")})
    if selected:
        r = reference()["model"]
        verify_files(policy, {"model_000296.pt": r["model_sha256"], "meta_000296.json": r["metadata_sha256"]})
    require(is_zipfile(policy / "model_000296.pt"), "Incomplete packaged checkpoint archive")
    metadata = load(policy / "meta_000296.json")
    require(metadata["model_config"] == recipe()["model_config"], "Unexpected packaged model architecture")
    check_ledger(metadata["compute_ledger"])
    data = load(path / "data_manifest.json")
    require(data["problems"] == [], f"Official packaging data warnings: {data['problems']}")
    expected = {(kind, name): fp for stage in recipe()["compute_ledger"]["stages"]
                for kind, names in stage["data"].items() for name, fp in names.items()}
    keys = [(m["kind"], m["name"]) for m in data["sources"]]
    require(len(keys) == len(expected) and set(keys) == expected.keys(), "Packaged data sources differ from the ledger")
    for m in data["sources"]:
        kind, name = m["kind"], m["name"]
        match_manifest(name, kind, expected[kind, name], m)
    card = load(path / "data_card.json")
    card_keys = [(m["kind"], m["name"]) for m in card["sources"]]
    require(card["data_flops"] == 0 and card["notes"].strip()
            and len(card_keys) == len(expected) and set(card_keys) == expected.keys()
            and all(m["how_used"].strip() not in ("", "<fill in>") for m in card["sources"]),
            "Incomplete data card or unexpected selection FLOPs")
    print("Package structure, weights policy, tokenizer, data and strict budget verified")


def check_evaluation(path, *, selected=False):
    result = load(path)
    from scripts.evaluate import OFFICIAL_CONFIG
    require(result["config"] == OFFICIAL_CONFIG and result["suite"] == "data/val", "Evaluation settings differ")
    budget = result["budget"]
    expected = recipe()["compute_ledger"]
    require(budget["within_budget"] and budget["budget_flops"] == BUDGET and budget["total_flops"] <= BUDGET
            and math.isclose(budget["total_flops"], expected["train_flops"], rel_tol=1e-14)
            and budget["rl_flops"] == 0 and budget["data_flops"] == 0, "Invalid evaluation budget")
    summary = result["summary"]
    subsets = summary["subsets"]
    require({k: v["n"] for k, v in subsets.items()} == {
        "math/arithmetic": 200, "math/gsm8k_easy": 147, "code/python_math": 200, "code/mbpp_easy": 91
    } and summary["num_problems"] == 638, "Expected the full released suite")
    require(math.isclose(sum(row["accuracy"] for row in subsets.values()) / 4,
                         summary["final_score"], abs_tol=1e-12), "Official aggregate score mismatch")
    if selected:
        scores = reference()["model"]["subsets_pp"]
        require(all(math.isclose(100 * v["accuracy"], scores[k], abs_tol=1e-10) for k, v in subsets.items()),
                "Packaged validation differs from the archived subset counts. Preserve results and investigate.")
    print(f"Official validation and strict budget verified: {100 * summary['final_score']:.4f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check-code", "prepare-pt", "check-tokenizer", "check-data",
                                           "check-selected", "check-package", "check-evaluation", "sft-mixture"))
    parser.add_argument("value", nargs="?")
    parser.add_argument("--selected", action="store_true", help="Require original weight and metadata hashes or scores")
    args = parser.parse_args()
    if args.action == "check-code":
        check_code()
    elif args.action == "sft-mixture":
        print(reference()["sft_weights"])
    elif args.action == "check-package":
        check_package(Path(args.value), selected=args.selected)
    elif args.action == "check-evaluation":
        check_evaluation(Path(args.value), selected=args.selected)
    else:
        import os
        base = Path(os.environ["NANOCHAT_BASE_DIR"])
        if args.action == "prepare-pt":
            prepare_pt(base, args.value)
        elif args.action == "check-tokenizer":
            verify_files(base / "tokenizer", reference()["tokenizer_sha256"])
        elif args.action == "check-data":
            check_data(base)
        else:
            check_selected(base, Path(args.value) if args.value else None)


if __name__ == "__main__":
    main()
