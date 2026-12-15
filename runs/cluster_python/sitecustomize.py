"""Use the cluster's existing CA bundle for certifi-based HTTPS clients.

Opt-in through CLUSTER_CA_BUNDLE; certificate verification remains enabled.
The fixed dataset/tokenizer scripts use certifi explicitly, hence SSL_CERT_FILE
alone does not configure all their HTTPS requests.
"""
import os

# Site-only opt-in for the filtered campaign. Each torchrun rank gets local
# compiler caches, including children whose runner supplied a shared cache path.
if os.environ.get("FILTERED_LOCAL_COMPILE_CACHE") == "1":
    import tempfile
    from pathlib import Path
    job = os.environ.get("SLURM_JOB_ID", "controller")
    rank = os.environ.get("LOCAL_RANK", "launcher")
    root = Path(tempfile.gettempdir()) / f"cs433-filtered-{os.getuid()}-{job}" / rank
    for variable, directory in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")]:
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)

bundle = os.environ.get("CLUSTER_CA_BUNDLE")
if bundle:
    import certifi
    certifi.where = lambda: bundle
