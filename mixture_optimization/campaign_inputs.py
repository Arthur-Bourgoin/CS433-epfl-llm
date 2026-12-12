"""Read-only input checks and the approved pretraining capacity measurement."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.experiment_checkpoints import read_json, safe_name, sha256, tokenizer_fingerprints
from .campaign import now, require
from .design import P_SOURCES, Q_SOURCES, ROOT, digest


GIB = 1024**3
DEPENDENCIES = ("torch", "numpy", "tiktoken", "rustbpe", "pyarrow", "filelock", "kernels", "wandb", "psutil")
HISTORICAL_TOKENIZER_BYTES = "39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996"
SUBSETS = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}
CHECKPOINT_ROOTS = ("base_checkpoints", "chatsft_checkpoints")


def storage_plan(campaign):
    settings = campaign.settings["storage"]
    top_k = campaign.settings["sft_top_k"]
    keep_all = campaign.state["reduced"] or top_k is None
    children = len(campaign.children)
    bundles = {
        "parents": len(campaign.parents),
        "successful_sft": children if keep_all else min(top_k, children),
        "concurrent_temporary": min(campaign.concurrency, len(campaign.parents) + children),
        "failed_attempt_reserve": settings["failed_attempt_reserve"],
    }
    return {
        "checkpoint_bundles": bundles,
        "estimated_bundle_gib": settings["checkpoint_gib"],
        "working_reserve_gib": settings["working_reserve_gib"],
        "preflight_required_free_gib": sum(bundles.values()) * settings["checkpoint_gib"] + settings["working_reserve_gib"],
    }


def require_checkpoint_space(base, required_gib):
    free = {name: shutil.disk_usage(base / name).free / GIB for name in CHECKPOINT_ROOTS}
    require(min(free.values()) >= required_gib,
            f"Checkpoint storage needs {required_gib:.1f} GiB free under this plan "
            f"(lowest available {min(free.values()):.1f} GiB)")
    return free


def check_admission_space(campaign, base, *, outstanding_count):
    storage = campaign.settings["storage"]
    temporary = (outstanding_count + 1) * storage["checkpoint_gib"]
    require_checkpoint_space(base, storage["working_reserve_gib"] + temporary)


def shared_base():
    value = os.environ.get("NANOCHAT_BASE_DIR")
    require(value and Path(value).is_absolute() and Path(value).is_dir(),
            "Set NANOCHAT_BASE_DIR to an existing absolute shared directory")
    return Path(value).resolve()


def stamp(path):
    stat = path.stat()
    require(path.is_file() and stat.st_size > 0, f"Missing or empty file {path}")
    return [stat.st_size, stat.st_mtime_ns]


def runtime_identity():
    return {"python": sys.version, "packages": {package: version(package) for package in DEPENDENCIES}}


def source_identity():
    paths = [path for group in ("nanochat", "scripts", "tasks", "solvers", "mixture_optimization")
             for path in (ROOT / group).glob("*.py")]
    paths += [ROOT / file for file in ("sft_filters.py", "pyproject.toml", "uv.lock")]
    return {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "files_sha256": digest({str(path.relative_to(ROOT)): sha256(path) for path in sorted(paths)})}


def benchmark_identity(recipe):
    from tasks.eval_suite import load_suite

    suite = ROOT / recipe["evaluation"]["suite"]
    files = sorted(path for family in ("math", "code") for path in suite.glob(f"{family}_*.jsonl"))
    items = load_suite(suite)
    counts = {key: sum(item["subset"] == key for item in items) for key in SUBSETS}
    require(counts == SUBSETS and len({item["id"] for item in items}) == len(items) == 638,
            "Official validation suite is missing or has an unexpected layout")
    return {path.name: sha256(path) for path in files}


def prepared_manifest(base, alias, kind):
    from nanochat.datapipe import PIPELINE_VERSION

    directory = base / "data" / ("sft" if kind == "sft" else "") / safe_name(alias)
    manifest_path = directory / "manifest.json"
    manifest = read_json(manifest_path)
    require(manifest["kind"] == kind and manifest["name"] == alias and manifest["pipeline_version"] == PIPELINE_VERSION,
            f"Wrong prepared build for {alias}")
    files = {str(manifest_path.relative_to(base)): stamp(manifest_path)}
    outputs = {}
    for output in manifest["outputs"]:
        path = directory / output["file"]
        require(path.resolve().is_relative_to(directory.resolve()), f"Invalid manifest output for {alias}")
        identity = stamp(path)
        require(identity[0] == output["bytes"], f"Prepared file size changed: {path}")
        files[str(path.relative_to(base))] = identity
        outputs[output["file"]] = output["content_sha256"]
    expected_fingerprint = hashlib.sha256(json.dumps(
        {"spec": manifest["spec"], "version": manifest["pipeline_version"],
         "outputs": list(outputs.items())}, sort_keys=True).encode()).hexdigest()
    require(manifest["fingerprint"] == expected_fingerprint, f"Invalid build fingerprint for {alias}")
    splits = ("train.jsonl", "val.jsonl") if kind == "sft" else ("train/", "val/")
    require(all(any(name.startswith(split) for name in outputs) for split in splits),
            f"Missing train or validation build for {alias}")
    return directory, manifest, files, outputs


def measure_capacity(base, aliases, threads=4):
    """Stream prepared Parquets and count exactly one official BOS per document."""
    import pyarrow.parquet as pq
    from nanochat.tokenizer import RustBPETokenizer

    prepared = {alias: prepared_manifest(base, alias, "pretrain") for alias in aliases}
    fingerprints = tokenizer_fingerprints(base)
    tokenizer = RustBPETokenizer.from_directory(str(base / "tokenizer"))
    require(tokenizer.get_vocab_size() == 32768, "Expected the official 32768-token tokenizer")
    report = {"schema_version": 1, "tokenizer": fingerprints,
              "convention": "sum(len(official tokenizer encode(document, prepend=BOS))) over prepared train rows",
              "sources": {}}
    for alias, (directory, manifest, files, outputs) in prepared.items():
        tokens = [0] * 8
        docs = [0] * 8
        for relative, expected in outputs.items():
            path = directory / relative
            wrapped = pq.ParquetFile(path)
            is_train = relative.startswith("train/")
            content = hashlib.sha256()
            for group in range(wrapped.num_row_groups):
                for batch in wrapped.iter_batches(batch_size=512, row_groups=[group], columns=["text"]):
                    texts = batch.column(0).to_pylist()
                    for text in texts:
                        content.update(text.encode("utf-8") + b"\0")
                    if is_train:
                        ids = tokenizer.encode(texts, prepend=tokenizer.get_bos_token_id(), num_threads=threads)
                        for offset, row in enumerate(ids):
                            rank = ((group % 8) if wrapped.num_row_groups >= 8 else offset % 8)
                            docs[rank] += 1
                            tokens[rank] += len(row)
            require(content.hexdigest() == expected, f"Prepared content hash changed: {path}")
        require(sum(docs) == manifest["counts"]["train"] and min(tokens) > 0, f"Invalid train counts for {alias}")
        require(all(stamp(base / name) == value for name, value in files.items()), f"Build changed while counting {alias}")
        report["sources"][alias] = {
            "fingerprint": manifest["fingerprint"], "spec": manifest["spec"], "raw_shards": len(manifest["inputs"]),
            "document_count": sum(docs), "val_document_count": manifest["counts"]["val"],
            "parquet_parts": sum(name.startswith("train/") for name in outputs), "tokens": sum(tokens),
            "rank_tokens": tokens, "rank_documents": docs, "files": files,
        }
        print(f"{alias}: {sum(docs):,} prepared train documents, {sum(tokens):,} BOS-inclusive tokens", file=sys.stderr)
    require(tokenizer_fingerprints(base) == fingerprints, "Tokenizer changed while counting")
    return report


def catalog_counts():
    """Query only the official preparation catalog's Parquet URL listings."""
    from scripts.prepare_data import SOURCES, hf_request

    return {name: len(json.loads(hf_request(
        f"https://huggingface.co/api/datasets/{entry['repo']}/parquet/{entry['config']}/{entry['split']}")))
        for name, entry in SOURCES.items()}


def verify_sft_build(base, alias, context, expected_spec, recorded):
    from nanochat.datapipe import sha256_file
    from scripts.compute_sft_token_masses import load_cached_token_masses

    directory, source, files, outputs = prepared_manifest(base, alias, "sft")
    require(source["spec"] == expected_spec, f"Unexpected SFT registry/filter spec for {alias}")
    require(sha256_file(directory / "val.jsonl") == outputs["val.jsonl"], f"Validation hash changed for {alias}")
    cache = base / "cache/sft_token_masses"
    try:
        metadata, lengths, _ = load_cached_token_masses(alias, context, cache)
    except (OSError, ValueError, RuntimeError) as error:
        raise ValueError(f"Missing or incompatible T={context} SFT cache for {alias}: {error}") from error
    identity = metadata["identity"]
    required = ("manifest_fingerprint", "train_sha256", "tokenizer_sha256", "context_length", "registry")
    require(all(identity[key] == recorded["identity"][key] for key in required)
            and int(lengths.sum()) == recorded["content_tokens"],
            f"Cluster SFT build or mass differs from the accepted design for {alias}")
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    file = cache / f"{alias}-ctx{context}-{cache_key}.npz"
    files[str(file.relative_to(base))] = stamp(file)
    return {"fingerprint": source["fingerprint"], "identity": identity,
            "content_tokens": int(lengths.sum()), "train_sha256": outputs["train.jsonl"]}, files


def build_freeze(campaign, base, capacities, accept_below=()):
    import torch

    require(torch.version.cuda, "The production interpreter needs a CUDA-enabled PyTorch build")
    freeze = {"checked_at": now(), "base": str(base), "source": source_identity(), "python": runtime_identity(),
              "tokenizer": tokenizer_fingerprints(base), "pretrain": {}, "sft": {}, "files": {}}
    recorded = campaign.manifest["source_masses"]["sft"]
    tokenizer_pkl = {row["identity"]["tokenizer_sha256"] for row in recorded.values() if row.get("identity")}
    require(tokenizer_pkl == {freeze["tokenizer"]["tokenizer.pkl"]}
            and freeze["tokenizer"]["token_bytes.pt"] == HISTORICAL_TOKENIZER_BYTES,
            "Expected Rayane's archived official tokenizer pickle and token-bytes tensor")
    require(capacities["schema_version"] == 1 and capacities["tokenizer"] == freeze["tokenizer"],
            "Capacity report has a different tokenizer or schema")
    recipe = campaign.manifest["recipe"]
    freeze["benchmark_fingerprints"] = benchmark_identity(recipe)
    aliases = campaign.settings["pretraining_aliases"]
    require(set(accept_below) <= set(aliases.values()), "Unknown alias in below-target approval")
    target = campaign.settings["prepared_token_target"]
    freeze["capacity_reviews"] = {}
    for registry, alias in aliases.items():
        _, source, files, outputs = prepared_manifest(base, alias, "pretrain")
        spec = source["spec"]
        require(set(spec) == {"registry", "num_shards"} and spec["registry"] == registry,
                f"Expected an unfiltered catalog build for {alias}")
        require(type(spec["num_shards"]) is int and spec["num_shards"] == len(source["inputs"]) > 0,
                f"Actual approved input shard count does not match the spec for {alias}")
        if alias in P_SOURCES:
            require(alias == registry and spec == recipe["reference_data_builds"]["pretraining"][registry],
                    f"Use a fresh alias for an expanded build of {registry}")
        suite = source.get("decontamination", {}).get("suites", [])
        require({entry["file"]: entry["sha256"] for entry in suite} == freeze["benchmark_fingerprints"],
                f"Expected the official benchmark decontamination build for {alias}")
        measured = capacities["sources"].get(alias, {})
        require(measured.get("fingerprint") == source["fingerprint"] and measured.get("files") == files
                and measured.get("document_count") == source["counts"]["train"]
                and measured.get("tokens", 0) > 0 and len(measured.get("rank_tokens", [])) == 8,
                f"Measure the current prepared capacity for {alias}")
        total = measured["tokens"]
        require(sum(measured["rank_tokens"]) == total and min(measured["rank_tokens"]) > 0,
                f"Invalid per-rank capacity for {alias}")
        require(total >= target or alias in accept_below,
                f"{alias} has {total:,} tokens below {target:,}. Review before explicitly accepting.")
        require(any(name.startswith("val/") and name.endswith(".parquet") for name in outputs),
                f"Validation Parquet missing for {alias}")
        freeze["pretrain"][alias] = source["fingerprint"]
        freeze["files"].update(files)
        freeze["capacity_reviews"][registry] = {
            "alias": alias, "tokens": total, "target": target, "below_target_accepted": total < target,
            "raw_shards": measured["raw_shards"], "rank_tokens": measured["rank_tokens"],
            "parent_demands": {row["parent_id"]: {
                "positions": row["p"][P_SOURCES.index(registry)] * recipe["pretraining"]["planned_tokens"],
                "nominal_passes": row["p"][P_SOURCES.index(registry)] * recipe["pretraining"]["planned_tokens"] / total,
                "worst_rank_nominal_passes": row["p"][P_SOURCES.index(registry)] * recipe["pretraining"]["planned_tokens"]
                                            / (8 * min(measured["rank_tokens"])),
            } for row in campaign.parents.values()},
        }
    context = recipe["architecture"]["context_length"]
    for alias in Q_SOURCES:
        verified, files = verify_sft_build(base, alias, context, recipe["reference_data_builds"]["sft"][alias], recorded[alias])
        freeze["files"].update(files)
        freeze["sft"][alias] = verified
    for kind in CHECKPOINT_ROOTS:
        directory = base / kind
        directory.mkdir(exist_ok=True)
        require(os.access(directory, os.W_OK), f"Checkpoint directory is not writable: {directory}")
    freeze["storage_plan_at_freeze"] = storage_plan(campaign)
    required = freeze["storage_plan_at_freeze"]["preflight_required_free_gib"]
    free = require_checkpoint_space(base, required)
    freeze.update({f"free_gib_{name}": count for name, count in free.items()})
    freeze["data_id"] = digest({key: freeze[key] for key in ("tokenizer", "pretrain", "sft", "benchmark_fingerprints")})
    return freeze


def check_frozen(campaign, base, *, worker=False, storage=True):
    freeze = campaign.state["freeze"]
    require(freeze and freeze["base"] == str(base), "Run production preflight and freeze this shared data root first")
    require(source_identity() == freeze["source"] and runtime_identity() == freeze["python"],
            "Frozen code revision or Python dependencies changed")
    require(tokenizer_fingerprints(base) == freeze["tokenizer"], "Frozen tokenizer changed")
    for relative, expected in freeze["files"].items():
        require(stamp(base / relative) == expected, f"Frozen input changed: {relative}")
    require(benchmark_identity(campaign.manifest["recipe"]) == freeze["benchmark_fingerprints"],
            "Frozen official validation suite changed")
    if storage:
        check_admission_space(campaign, base, outstanding_count=0)
    if worker:
        import torch
        require(torch.cuda.device_count() == campaign.settings["slurm"]["gpus"],
                "Unexpected visible GPU count on the compute node")
