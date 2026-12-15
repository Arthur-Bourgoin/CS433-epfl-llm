"""Site orchestration: reviewed preflight -> smoke -> pilot -> both tranches.

Uses existing campaign APIs and CLI checks, with durable evidence and four-hour
CPU controller renewal. A failed validation stops progression for investigation.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from filelock import FileLock
from mixture_optimization.campaign import Campaign, require
from mixture_optimization.campaign_results import write_observations
from mixture_optimization.campaign_slurm import Slurm, refresh, status
from scripts.mixture_campaign import execute, parser_for_cli
from scripts.run_experiment import write_json

ROOT = Path('/vast/alili/cs433-stage1-filtered')
PROD = ROOT / 'production'
SMOKE = ROOT / 'smoke'


def cli(*args):
    print('campaign', *map(str, args), flush=True)
    return execute(parser_for_cli().parse_args(list(map(str, args))))


def review(path, tranche, reduced):
    campaign = Campaign(path)
    with campaign.lock:
        campaign = Campaign(path)
        refresh(campaign, Slurm(campaign.settings['slurm']))
        view = status(campaign)
        selected = set(campaign.selection(tranche))
        rows = [r for r in view['rows'] if r['logical_id'] in selected]
        bad = [r for r in rows if r['status'] in {'failed', 'runner_incomplete', 'incompatible_result', 'waiting_for_parent_review'}]
        require(not bad, f'Campaign execution needs review: {bad}')
        require(not any(r['slurm_state'] in {'UNKNOWN', 'SUBMITTING'} for r in rows),
                'Ambiguous scheduler reservation: inspect before continuing')
        if not all(r['status'] == 'completed' for r in rows):
            return False
        collected = write_observations(campaign)
        valid = collected['reduced_pilot_observations' if reduced else 'observations']
        expected = selected & campaign.children.keys()
        require(expected <= {r['logical_experiment_id'] for r in valid}, 'Missing compatible benchmark observations')
        evidence = []
        for row in rows:
            attempt = next(a for a in campaign.state['attempts'] if a['attempt_id'] == row['attempt_id'])
            result = campaign.result(attempt)
            log_path = path / attempt['attempt_id'] / 'train.log'
            log = log_path.read_text() if log_path.exists() else ''
            peaks = re.findall(r'Peak memory usage: ([0-9.]+)MiB', log)
            entry = {'attempt': attempt['attempt_id'], 'job_id': attempt['job_id'],
                     'runtime': result.get('runtime'), 'peak_gpu_memory_mib': peaks,
                     'benchmarks': result.get('benchmarks'), 'pretrain_exposure': result.get('pretrain_exposure'),
                     'sft_exposure': result.get('sft_exposure'), 'compute_ledger': result.get('compute_ledger')}
            if tranche == 'production-pilot' and attempt['phase'] == 'pretrain':
                exposure = result.get('pretrain_exposure', {})
                sources = exposure.get('sources', {})
                require(sources, 'Missing production pilot exposure')
                error = max(abs(r['actual_input_proportion'] - r['requested_proportion']) for r in sources.values())
                entry['max_input_share_error_pp'] = 100 * error
                require(error <= .002, f'Production mixture error {100*error:.4f}pp exceeds reviewed ~0.2pp target')
            evidence.append(entry)
        write_json(path / f'{tranche}-autonomous-review.json', {
            'passed': True, 'review': 'Existing campaign compatibility/benchmark checks plus pilot input-share check',
            'host_rss': 'Consult Slurm accounting if available; site slurmdbd historically unavailable',
            'attempts': evidence, 'production_pilot_timing': collected.get('production_pilot_timing')})
        return True


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    state_path = ROOT / 'workflow.json'
    with FileLock(str(ROOT / 'workflow.lock'), timeout=0):
        state = json.loads(state_path.read_text()) if state_path.exists() else {'stage': 'preflight', 'controller_jobs': []}
        state['controller_jobs'].append(os.environ.get('SLURM_JOB_ID'))
        write_json(state_path, state)
        try:
            if state['stage'] == 'preflight':
                capacity = json.loads((PROD / 'capacity.json').read_text())
                campaign = Campaign(PROD)
                target = campaign.settings['prepared_token_target']
                require(capacity['sources']['finemath_joint64']['tokens'] >= target,
                        'FineMath also below target: explicit review required before accepting')
                write_json(ROOT / 'capacity-review.json', capacity)
                for path in [PROD, SMOKE]:
                    frozen = cli('preflight', '--campaign', path, '--capacities', PROD / 'capacity.json',
                                 '--accept-below-target', 'fineweb_edu2_joint15', 'codeparrot_joint10', '--freeze')
                    write_json(path / 'preflight-review.json', frozen)
                state['stage'] = 'smoke'
                write_json(state_path, state)
            while state['stage'] != 'finished':
                stage = state['stage']
                path, tranche = (SMOKE, 'all') if stage == 'smoke' else (PROD, 'production-pilot' if stage == 'pilot' else 'all')
                cli('launch', '--campaign', path, '--tranche', tranche, '--submit', '--once')
                if review(path, tranche, stage == 'smoke'):
                    if stage == 'pilot':
                        cli('approve', '--campaign', PROD, '--after-pilot-review')
                    state['stage'] = {'smoke': 'pilot', 'pilot': 'all', 'all': 'finished'}[stage]
                    write_json(state_path, state)
                    continue
                if time.monotonic() - start > 10800:
                    job = subprocess.check_output([
                        'sbatch', '--parsable', f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                        '--kill-on-invalid-dep=yes', f'--chdir={Path.cwd()}', '--job-name=filtered_controller',
                        f'--output={ROOT}/controller-%j.log', 'runs/slurm_filtered_controller.sh'], text=True).strip()
                    state['successor_job'] = job
                    write_json(state_path, state)
                    print('Controller successor:', job, flush=True)
                    return
                time.sleep(30)
        except BaseException as error:
            state['error'] = repr(error)
            write_json(state_path, state)
            raise


if __name__ == '__main__':
    main()
