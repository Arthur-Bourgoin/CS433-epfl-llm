"""Site probe: shared visibility, inter-node file locks, CUDA and eight A100 devices."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

from filelock import FileLock, Timeout
import torch


def main():
    rank = int(os.environ["SLURM_NODEID"])
    base = Path(os.environ["NANOCHAT_BASE_DIR"])
    root = Path("results/stage1_cluster")
    job = os.environ["SLURM_JOB_ID"]
    marker = base / f"stage1-lock-{job}.ready"
    done = base / f"stage1-lock-{job}.verified"
    lock = FileLock(str(base / f"stage1-lock-{job}.lock"))
    if rank == 0:
        with lock:
            marker.write_text(socket.gethostname())
            deadline = time.monotonic()+90
            while not done.exists() and time.monotonic()<deadline:
                time.sleep(1)
            assert done.exists(), "Other node did not verify shared lock"
    else:
        deadline = time.monotonic()+90
        while not marker.exists() and time.monotonic()<deadline:
            time.sleep(1)
        assert marker.exists(), "Shared marker not visible"
        try:
            lock.acquire(timeout=2)
        except Timeout:
            done.write_text(socket.gethostname())
        else:
            lock.release()
            raise AssertionError("Cross-node lock was not exclusive")
    assert torch.cuda.is_available() and torch.cuda.device_count() == 8
    devices = []
    for i in range(8):
        p=torch.cuda.get_device_properties(i)
        assert "A100" in p.name and p.total_memory>75*1024**3
        devices.append({"index":i,"name":p.name,"memory":p.total_memory,"uuid":str(p.uuid)})
    report={"node":socket.gethostname(),"job":job,"rank":rank,"torch":torch.__version__,
            "cuda":torch.version.cuda,"nccl":torch.cuda.nccl.version(),"devices":devices,
            "cross_node_lock":True,"base_free_gib":shutil.disk_usage(base).free/2**30,
            "cache_free_gib":shutil.disk_usage("/tmp").free/2**30,
            "gpu_topology":subprocess.check_output(["nvidia-smi","topo","-m"],text=True)}
    (root/f"node-probe-{job}-{rank}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__": main()
