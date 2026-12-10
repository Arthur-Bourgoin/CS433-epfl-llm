"""Read and validate the checkpoint evidence used by the experiment runner."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import is_zipfile

from nanochat.compute import ledger_from_meta


CHECKPOINT_DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints"}
LEDGER_STAGES = {"base": "base_train", "sft": "sft"}
VALID_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def safe_name(value):
    if not isinstance(value, str) or not VALID_NAME.fullmatch(value):
        raise ValueError(f"Invalid experiment identifier or checkpoint tag: {value!r}")
    return value


def positive_int(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenizer_fingerprints(base):
    tokenizer = base / "tokenizer"
    return {name: sha256(tokenizer / name) for name in ("tokenizer.pkl", "token_bytes.pt")}


def file_identity(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing, empty or symlinked checkpoint file: {path}")
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@dataclass
class Checkpoint:
    directory: Path
    source: str
    tag: str
    step: int
    meta: dict
    ledger: dict
    files: dict
    metadata_sha256: str
    optimizer_ranks: list
    completion: dict | None = None

    @property
    def model(self):
        return self.directory / f"model_{self.step:06d}.pt"

    @property
    def marker(self):
        return self.directory / f"runner_{self.step:06d}.json"

    @property
    def spec(self):
        return f"{self.source}:{self.tag}:{self.step}"

    def reference(self, experiment_id):
        return {"experiment_id": experiment_id, "source": self.source, "tag": self.tag,
                "step": self.step, "stage_uids": [s["uid"] for s in self.ledger["stages"]],
                "metadata_sha256": self.metadata_sha256,
                "training_world_size": (self.completion or {}).get("num_gpus")}

    def verify_unchanged(self):
        current = read_checkpoint(self.directory.parent.parent, self.source, self.tag, self.step)
        if current.metadata_sha256 != self.metadata_sha256 or current.files != self.files:
            raise RuntimeError(f"Checkpoint changed during the experiment: {self.spec}")


def read_checkpoint(base, source, tag, step):
    if source not in CHECKPOINT_DIRS:
        raise ValueError(f"Unsupported checkpoint source: {source!r}")
    safe_name(tag)
    positive_int(step, "checkpoint.step")
    directory = base / CHECKPOINT_DIRS[source] / tag
    if directory.is_symlink():
        raise ValueError(f"Symlinked checkpoint directory: {directory}")
    meta_path = directory / f"meta_{step:06d}.json"
    model_path = directory / f"model_{step:06d}.pt"
    files = {path.name: file_identity(path) for path in (meta_path, model_path)}
    raw_meta = meta_path.read_bytes()
    meta = json.loads(raw_meta)
    ledger = ledger_from_meta(meta)
    stages = ledger["stages"]
    uids = [s.get("uid") for s in stages]
    if (not stages or any(not isinstance(uid, str) or not uid for uid in uids)
            or len(set(uids)) != len(uids)):
        raise ValueError(f"Missing or invalid compute ledger stage IDs in {meta_path}")
    final = stages[-1]
    if (meta["step"] != step or final.get("stage") != LEDGER_STAGES[source]
            or final.get("step") != step or final.get("model_tag") != tag):
        raise ValueError(f"Checkpoint metadata does not match {source}:{tag}:{step}")
    costs = [stage["flops"] for stage in stages]
    if (any(not math.isfinite(cost) or cost < 0 for cost in costs)
            or not math.isclose(sum(costs), ledger["train_flops"], rel_tol=1e-12)):
        raise ValueError(f"Inconsistent compute ledger in {meta_path}")
    ranks = []
    for path in directory.glob(f"optim_{step:06d}_rank*.pt"):
        match = re.fullmatch(r"optim_\d+_rank(\d+)\.pt", path.name)
        if match:
            ranks.append(int(match[1]))
            files[path.name] = file_identity(path)
    return Checkpoint(directory, source, tag, step, meta, ledger, files,
                      hashlib.sha256(raw_meta).hexdigest(), sorted(ranks))


def require_optimizer(checkpoint, world):
    if checkpoint.optimizer_ranks != list(range(world)):
        raise ValueError(f"Optimizer topology mismatch for {checkpoint.spec}: "
                         f"found ranks {checkpoint.optimizer_ranks}, expected {list(range(world))}")


def load_completed(base, ref, fingerprints, optimizer_world=None):
    """Require a runner completion record or explicitly attested legacy provenance."""
    experiment_id = safe_name(ref["experiment_id"])
    ckpt = read_checkpoint(base, ref.get("source", "base"), ref["tag"], ref["step"])
    expected = ckpt.meta.get("user_config", {}).get("num_iterations")
    if ckpt.marker.exists() or ckpt.marker.is_symlink():
        file_identity(ckpt.marker)
        record = read_json(ckpt.marker)
        if (record["experiment_id"] != experiment_id or record["spec"] != ckpt.spec
                or record["files"] != ckpt.files or record["metadata_sha256"] != ckpt.metadata_sha256):
            raise ValueError(f"Completion record does not match {ckpt.spec} ({experiment_id})")
        if record["tokenizer_fingerprints"] != fingerprints:
            raise ValueError(f"Tokenizer fingerprint mismatch for {ckpt.spec}")
        ckpt.completion = record
    else:
        if expected != ckpt.step:
            raise ValueError(f"No evidence that {ckpt.spec} reached its final training step")
        expected_hash = ref.get("tokenizer_sha256")
        if not expected_hash or expected_hash != fingerprints["tokenizer.pkl"]:
            raise ValueError(f"Missing or mismatched legacy tokenizer fingerprint for {ckpt.spec}")
        # Legacy metadata precedes optimizer writes. Require a full acknowledged set
        # of shards even if this particular consumer only needs the model weights.
        try:
            world = positive_int(ref.get("training_world_size"), "checkpoint.training_world_size")
        except ValueError as error:
            raise ValueError(f"Legacy checkpoint {ckpt.spec} requires its original training_world_size") from error
        require_optimizer(ckpt, world)
        # The trainers use torch.save's ZIP format. Check that the archive footer
        # was written without loading multi-GB weights or optimizer tensors.
        for name in ckpt.files:
            if name.endswith(".pt") and not is_zipfile(ckpt.directory / name):
                raise ValueError(f"Incomplete or invalid PyTorch checkpoint file: {ckpt.directory / name}")
        ckpt.completion = {"num_gpus": world, "legacy": True}
    if optimizer_world is not None:
        if ckpt.completion["num_gpus"] != optimizer_world:
            raise ValueError(f"Optimizer topology mismatch for {ckpt.spec}: checkpoint used "
                             f"{ckpt.completion['num_gpus']} GPUs, child requests {optimizer_world}")
        require_optimizer(ckpt, optimizer_world)
    return ckpt
