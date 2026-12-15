"""Remove only this campaign's inactive, user-owned local compiler caches."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def cleanup(current_only=False):
    current = os.environ['SLURM_JOB_ID']
    state = json.loads(Path('/vast/alili/cs433-stage1-filtered/production/campaign.json').read_text())
    known = {str(a['job_id']) for a in state['attempts'] if a.get('job_id')}
    if current_only:
        jobs = {current} & known
    else:
        # Fail closed if the scheduler cannot establish which jobs remain active.
        active = set(subprocess.check_output(
            ['squeue', '--noheader', '--user', str(os.getuid()), '--format=%A'],
            text=True, timeout=30).split())
        jobs = known - active - {current}
    before = shutil.disk_usage('/tmp').free
    removed = 0
    for job in jobs:
        if not job.isdecimal():
            continue
        path = Path('/tmp') / f'cs433-filtered-{os.getuid()}-{job}'
        if path.is_dir() and not path.is_symlink() and path.stat().st_uid == os.getuid():
            shutil.rmtree(path)
            removed += 1
    print(json.dumps({'host': os.uname().nodename, 'removed_job_cache_dirs': removed,
                      'free_bytes_before': before, 'free_bytes_after': shutil.disk_usage('/tmp').free}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-only', action='store_true')
    cleanup(parser.parse_args().current_only)
