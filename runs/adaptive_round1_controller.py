"""Launch the reviewed round-1 extension using the unchanged frozen worker code."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from filelock import FileLock
from mixture_optimization.campaign import Campaign, require
from mixture_optimization.campaign_inputs import check_frozen, shared_base
from mixture_optimization.campaign_slurm import Slurm, refresh, status
from runs.filtered_controller_resume import install_worker_cleanup, normalize_waiting_children
from scripts.filtered_cluster_controller import cli, PROD
from scripts.run_experiment import write_json

ROOT = Path('/vast/alili/cs433-stage1-filtered/adaptive-round1')
SHA = 'd4160c96a1b95cef9db2afafdbba22783004c40882a17c8199aac18b18bd67d6'


def main():
    install_worker_cleanup()
    start = time.monotonic()
    with FileLock(str(ROOT / 'controller.lock'), timeout=0):
        path = ROOT / 'workflow.json'
        workflow = json.loads(path.read_text()) if path.exists() else {'stage': 'reviewed', 'jobs': []}
        workflow['jobs'].append(os.environ['SLURM_JOB_ID'])
        write_json(path, workflow)
        try:
            extension_path = ROOT / 'batch/extension.json'
            require(hashlib.sha256(extension_path.read_bytes()).hexdigest() == SHA, 'Reviewed batch checksum changed')
            extension = json.loads(extension_path.read_text())
            require(len(extension['parents']) == 6 and len(extension['children']) == 56, 'Unexpected batch size')
            campaign = Campaign(PROD)
            check_frozen(campaign, shared_base(), storage=False)
            if workflow['stage'] == 'reviewed':
                archive = ROOT / 'before-append'
                archive.mkdir(exist_ok=True)
                for name in ['campaign.json', 'manifest.json', 'observations.json']:
                    destination = archive / name
                    if not destination.exists():
                        shutil.copyfile(PROD / name, destination)
                # append validates batch, recipe/data identities and parent references.
                cli('append', '--campaign', PROD, '--batch', extension_path)
                workflow['stage'] = 'running'
                workflow['review'] = {'extension_sha256': SHA, 'model': 'separable/strong',
                    'mean_cv_rmse_pp': 3.409, 'interval_coverage_range': [0.357, 0.513],
                    'methods': [0.25, 0.25, 0.50], 'confirmation_source': 'observed',
                    'rationale': 'Poor interval calibration: prioritize empirical local exploration and confirmations; retain model-led probes.',
                    'incremental_flops': 21001753496144314368}
                write_json(path, workflow)
            ids = [row['experiment_id'] for row in extension['children']]
            while workflow['stage'] != 'finished':
                cli('launch', '--campaign', PROD, '--ids', *ids, '--submit', '--once')
                campaign = Campaign(PROD)
                with campaign.lock:
                    campaign = Campaign(PROD)
                    refresh(campaign, Slurm(campaign.settings['slurm']))
                    view = normalize_waiting_children(status(campaign), campaign.state['requests'])
                    selected = set(ids) | {r['parent_id'] for r in extension['parents']}
                    rows = [r for r in view['rows'] if r['logical_id'] in selected]
                    bad = [r for r in rows if r['status'] in {'failed', 'runner_incomplete', 'incompatible_result', 'waiting_for_parent_review'}]
                    require(not bad, f'Round 1 requires review: {bad}')
                    require(not any(r['slurm_state'] in {'UNKNOWN', 'SUBMITTING'} for r in rows), 'Ambiguous submission')
                    workflow['progress'] = rows
                    write_json(path, workflow)
                if all(r['status'] == 'completed' for r in rows):
                    cli('collect', '--campaign', PROD)
                    observations = json.loads((PROD / 'observations.json').read_text())
                    completed = [r for r in observations['observations'] if r['logical_experiment_id'] in ids]
                    require(len(completed) == 56, 'Missing compatible round-1 scores')
                    write_json(ROOT / 'round1-observations.json', completed)
                    workflow['stage'] = 'finished'
                    write_json(path, workflow)
                    return
                if time.monotonic() - start > 10800:
                    workflow['successor_job'] = subprocess.check_output([
                        'sbatch', '--parsable', f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                        '--kill-on-invalid-dep=yes', f'--chdir={Path.cwd()}', '--job-name=adaptive_round1_controller',
                        f'--output={ROOT}/controller-%j.log', 'runs/slurm_adaptive_round1_controller.sh'], text=True).strip()
                    write_json(path, workflow)
                    return
                time.sleep(30)
        except BaseException as error:
            workflow['error'] = repr(error)
            write_json(path, workflow)
            raise


if __name__ == '__main__':
    main()
