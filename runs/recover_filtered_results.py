"""Preserve results, relocate collector output to VAST, register eval recoveries."""
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
from mixture_optimization.campaign import Campaign
from mixture_optimization.campaign_inputs import source_identity, shared_base, check_frozen
from mixture_optimization.campaign_slurm import Slurm, refresh, retry
from runs.filtered_controller_resume import install_worker_cleanup
from scripts.filtered_cluster_controller import cli, PROD, ROOT
from scripts.run_experiment import write_json


def main():
    active = subprocess.check_output(['squeue', '--noheader', '--user', str(os.getuid()),
                                     '--format=%j'], text=True).splitlines()
    assert not any(n.startswith('mix-') or n == 'filtered_controller' for n in active), active
    campaign = Campaign(PROD)
    expected_source = campaign.state['freeze']['source']
    assert source_identity() == expected_source
    source = Path.cwd() / 'results'
    destination = ROOT / 'checkout-results'
    backup = Path.cwd() / 'results.nfs-before-vast'
    if not source.is_symlink():
        assert not backup.exists(), 'Investigate existing migration backup'
        destination.mkdir(exist_ok=True)
        subprocess.run(['rsync', '-a', '--exclude=.collect.lock', str(source) + '/', str(destination) + '/'], check=True)
        assert not (destination / '.collect.lock').is_symlink()
        with FileLock(str(destination / '.collect.lock'), timeout=5):
            print('Regular VAST collector lock acquired', flush=True)
        source.rename(backup)
        source.symlink_to(destination, target_is_directory=True)
    else:
        assert source.resolve() == destination
    assert source_identity() == expected_source
    check_frozen(Campaign(PROD), shared_base(), storage=False)
    install_worker_cleanup()
    with campaign.lock:
        campaign = Campaign(PROD)
        refresh(campaign, Slurm(campaign.settings['slurm']))
        recoveries = []
        for logical, attempt in campaign.latest().items():
            if attempt['slurm_state'] != 'FAILED':
                continue
            result = campaign.result(attempt)
            # Only known post-training collector failures are recovered here.
            assert result.get('status') == 'completed', (logical, result.get('error'))
            log = campaign.path / attempt['attempt_id'] / f"slurm-{attempt['job_id']}.out"
            text = log.read_text()
            assert 'collect_results.py' in text and ('Too many levels of symbolic links' in text or 'baseline_variance.csv.tmp' in text), logical
            retry(campaign, logical, shared_base())
            assert campaign.state['requests'][logical].startswith('eval:'), logical
            recoveries.append({'logical_id': logical, 'failed_job': attempt['job_id'],
                               'operation': campaign.state['requests'][logical]})
        campaign.save()
        write_json(ROOT / 'collection-recovery.json', {'backup': str(backup),
                   'output': str(destination), 'recoveries': recoveries})
    print(json.dumps(cli('collect', '--campaign', PROD), indent=2), flush=True)
    print('Registered evaluation-only recoveries:', len(recoveries), flush=True)


if __name__ == '__main__':
    main()
