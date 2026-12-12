"""Start persistent pilot-only controller on login node, with captured logs/PID."""
import json
import os
from pathlib import Path
import subprocess


def main():
    root = Path("/vast/alili/cs433-stage1/git-reference")
    log = root / "results/stage1_cluster/pilot-controller.log"
    marker = root / "results/stage1_cluster/controller.json"
    if marker.exists():
        raise FileExistsError(marker)
    with log.open("ab") as output:
        p = subprocess.Popen(["bash", "runs/stage1_pilot_controller.sh", "218022", "218024"],
            cwd=root, stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, env=os.environ.copy())
    marker.write_text(json.dumps({"pid":p.pid,"log":str(log),"capacity_job":"218022",
        "node_probe_job":"218024","scope":"smoke then production-pilot only"},indent=2)+"\n")
    print(marker.read_text())


if __name__ == "__main__": main()
