"""Site binding and compiler-cache cleanup without modifying frozen workers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil


def main():
    args=sys.argv[1:]
    manifest=Path(args[args.index('--manifest')+1])
    trial,=json.loads(manifest.read_text())['trials']
    ranks=1 if '--step' in args else trial['ranks']
    visible=os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ.get('SLURM_JOB_GPUS')
    if not visible:raise RuntimeError('No allocated CUDA GPU identity')
    devices=visible.split(',')
    if len(devices)<ranks:raise RuntimeError(f'Only {devices} allocated for {ranks} ranks')
    os.environ['CUDA_VISIBLE_DEVICES']=','.join(devices[:ranks])
    print(json.dumps({'site_allocated_visible_devices':devices,'worker_visible_devices':devices[:ranks],
        'note':'Cluster allocates full nodes; only requested scientific ranks exposed. Account allocation cost separately.'}),flush=True)
    try:
        result=subprocess.run([sys.executable,'-m','runs.final_autonomous_worker',*args])
    finally:
        path=Path('/tmp')/f'cs433-filtered-{os.getuid()}-{os.environ["SLURM_JOB_ID"]}'
        if path.is_dir() and not path.is_symlink() and path.stat().st_uid==os.getuid():
            shutil.rmtree(path)
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
