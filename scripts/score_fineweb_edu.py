"""Batch FineWeb educational regression with restartable scores and exact input identity.

One process/GPU, separate SQLite database per hash partition. No generation or prompt.
Reference precision is float32; optional bf16 is a different scoring configuration.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import shutil
import tempfile
import time

from scripts.download_edu_classifier import FILES, REPO, REVISION, sha256


def doc_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def integer_score(score):
    # Exact model-card convention: clip to [0,5], Python nearest-even round.
    return int(round(max(0, min(float(score), 5))))


def open_database(path, identity):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    # Rollback journal, not WAL: this database may live on shared NFS.
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS scores (hash TEXT PRIMARY KEY, score REAL NOT NULL, int_score INTEGER NOT NULL, tokens INTEGER NOT NULL, padded_tokens INTEGER NOT NULL, shard TEXT NOT NULL, row_index INTEGER NOT NULL)")
    encoded = json.dumps(identity, sort_keys=True)
    previous = db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    if previous is not None and previous[0] != encoded:
        db.close()
        raise ValueError("Cache identity differs (model/data/tokenizer/precision/partition); use another database")
    db.execute("INSERT OR IGNORE INTO metadata VALUES ('identity',?)", (encoded,))
    db.commit()
    return db


def run(args):
    import torch
    import pyarrow.parquet as pq
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    start = time.monotonic()
    model_dir = args.model.resolve()
    manifest = json.loads((model_dir / "download_manifest.json").read_text())
    assert manifest["repo"] == REPO and manifest["revision"] == REVISION
    for name in FILES:
        assert sha256(model_dir/name) == manifest["files"][name]["sha256"], name
    raw_dir = args.base_dir / "raw/HuggingFaceFW--fineweb/sample-10BT/train"
    paths = [raw_dir / f"{index:05d}.parquet" for index in range(args.start_shard, args.start_shard + args.shards)]
    if not all(path.is_file() for path in paths):
        raise ValueError("Missing raw FineWeb shards; use catalog-prepared downloads")
    reference = None
    if args.reference_manifest:
        if args.start_shard != 0:
            raise ValueError("Prefix reference manifests require --start-shard 0")
        reference = json.loads(args.reference_manifest.read_text())
        if (reference["spec"] != {"registry": "fineweb", "num_shards": args.shards}
                or len(reference["inputs"]) != args.shards):
            raise ValueError("Reference source does not match the requested raw FineWeb shards")
    # Read-only content hashes prevent silent cache reuse against changed raw shards.
    raw = [{"name": p.name, "bytes":p.stat().st_size, "sha256":sha256(p)} for p in paths]
    identity = {"repo":REPO,"revision":REVISION,"files":manifest["files"],
                "raw_shards":raw,"dtype":args.dtype,"max_length":512,"truncation":"right_prefix",
                "batch_size":args.batch_size,"partition":args.partition,"partitions":args.partitions,
                "seed":42,"transformers":version("transformers"),"torch":torch.__version__,
                "reference_source_fingerprint": reference["fingerprint"] if reference else None}
    temporary_directory = tempfile.TemporaryDirectory(prefix="edu-scores-")
    local_database = Path(temporary_directory.name) / "scores.sqlite"
    if args.database.exists():
        shutil.copyfile(args.database, local_database)
    db = open_database(local_database,identity)
    journal_path = args.database.with_suffix(".batches.jsonl")
    identity_path = args.database.with_suffix(".identity.json")
    encoded_identity = json.dumps(identity,sort_keys=True)
    if identity_path.exists() and identity_path.read_text() != encoded_identity:
        raise ValueError("Journal identity differs")
    identity_path.write_text(encoded_identity)
    if journal_path.exists():
        with journal_path.open() as stream, db:
            for line in stream:
                db.executemany("INSERT OR IGNORE INTO scores VALUES (?,?,?,?,?,?,?)",json.loads(line))
    journal = journal_path.open("a")
    def snapshot():
        db.commit()
        tmp=args.database.with_suffix(".sqlite.tmp")
        shutil.copyfile(local_database,tmp)
        with tmp.open("rb") as f: os.fsync(f.fileno())
        tmp.replace(args.database)
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=dtype, attn_implementation="eager").to(device).eval()
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 109483009, parameters
    stop = False
    def stop_requested(signum, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM,stop_requested)
    signal.signal(signal.SIGUSR1,stop_requested)
    new_documents = 0
    batches_scored = 0
    input_records = 0
    batches = []
    pending_keys = set()
    scoring_start = time.monotonic()

    def report(status):
        n,tokens,padded = db.execute("SELECT count(*),coalesce(sum(tokens),0),coalesce(sum(padded_tokens),0) FROM scores").fetchone()
        retention = {str(threshold): {"int_score_kept":db.execute("SELECT count(*) FROM scores WHERE int_score>=?",(threshold,)).fetchone()[0],
                    "raw_score_kept":db.execute("SELECT count(*) FROM scores WHERE score>=?",(threshold,)).fetchone()[0]}
                    for threshold in [1,2,3,4]}
        duration = time.monotonic()-scoring_start
        value = {"status":status,"identity":identity,"database":str(args.database.resolve()),
                 "documents_scored":n,"new_documents":new_documents,"records_visited_this_run":input_records,
                 "tokens_scored":tokens,"padded_token_positions":padded,
                 "data_flops":2*parameters*tokens,"padded_forward_flops_estimate":2*parameters*padded,
                 "flops_convention":"Project approximation 2*N*tokens, includes classifier special tokens; attention overhead not included.",
                 "histogram":dict(db.execute("SELECT int_score,count(*) FROM scores GROUP BY int_score")),
                 "threshold_counts":retention,"scoring_seconds":duration,
                 "documents_per_second":new_documents/duration if duration else None,
                 "total_seconds":time.monotonic()-start,"device":device,
                 "gpu":torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                 "job_id":os.environ.get("SLURM_JOB_ID"),"host":os.uname().nodename}
        temporary = args.output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
        temporary.replace(args.output)
        return value

    def flush():
        nonlocal new_documents, batches_scored
        if not batches: return
        inputs=tokenizer([item[1] for item in batches], return_tensors="pt",padding="longest",truncation=True,max_length=512)
        lengths=inputs["attention_mask"].sum(dim=1).tolist()
        padded=inputs["input_ids"].shape[1]
        with torch.inference_mode():
            scores=model(**{k:v.to(device) for k,v in inputs.items()}).logits.squeeze(-1).float().cpu().tolist()
        if not all(math.isfinite(s) for s in scores): raise ValueError("Non-finite score")
        batch_rows=[
                (digest,score,integer_score(score),length,padded,shard,row)
                for (digest,text,shard,row),score,length in zip(batches,scores,lengths)]
        journal.write(json.dumps(batch_rows)+"\n")
        journal.flush()
        os.fsync(journal.fileno())
        with db:
            db.executemany("INSERT INTO scores VALUES (?,?,?,?,?,?,?)",batch_rows)
        new_documents+=len(batches)
        batches_scored+=1
        batches.clear(); pending_keys.clear()
        if batches_scored == 1 or batches_scored % 100 == 0:
            snapshot()
            report("running")
            print(f"Committed {new_documents} new scores",flush=True)

    try:
        finished = True
        for path in paths:
            offset=0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=["text"]):
                for text in batch.column(0).to_pylist():
                    row=offset; offset+=1; input_records+=1
                    if stop or (args.wall_seconds and time.monotonic()-start>=args.wall_seconds):
                        finished=False; break
                    digest=doc_key(text)
                    if int(digest[:16],16)%args.partitions!=args.partition: continue
                    if digest in pending_keys or db.execute("SELECT 1 FROM scores WHERE hash=?",(digest,)).fetchone(): continue
                    batches.append((digest,text,path.name,row)); pending_keys.add(digest)
                    if len(batches)>=args.batch_size: flush()
                    if args.limit and new_documents+len(batches)>=args.limit:
                        finished=False; stop=True; break
                if stop or not finished: break
            if stop or not finished: break
        flush()
        snapshot()
        value=report("finished" if finished else "stopped")
        print(json.dumps(value,indent=2))
    except BaseException:
        report("failed")
        raise
    finally:
        journal.close()
        db.close()
        temporary_directory.cleanup()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--base-dir",type=Path,default=Path(os.environ.get("NANOCHAT_BASE_DIR","/nfs/alili/cs433-nanochat")))
    parser.add_argument("--database",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=32)
    parser.add_argument("--threads",type=int,default=8)
    parser.add_argument("--shards",type=int,default=8)
    parser.add_argument("--start-shard",type=int,default=0,help="First raw shard index (inclusive)")
    parser.add_argument("--reference-manifest",type=Path)
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--wall-seconds",type=int,default=0)
    parser.add_argument("--partition",type=int,default=0)
    parser.add_argument("--partitions",type=int,default=1)
    parser.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    parser.add_argument("--device",default="")
    args=parser.parse_args()
    assert args.batch_size>0 and args.shards>0 and args.start_shard>=0 and 0<=args.partition<args.partitions
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # The lock prevents accidental concurrent writers to one partition cache.
    from filelock import FileLock
    args.database.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.database)+".lock",timeout=0): run(args)


if __name__ == "__main__": main()
