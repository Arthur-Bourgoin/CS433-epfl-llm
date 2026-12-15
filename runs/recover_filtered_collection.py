"""Move the collector lock to VAST and recover the completed SFT via eval-only."""
import os
from pathlib import Path
import subprocess

from runs.filtered_controller_resume import install_worker_cleanup
from scripts.filtered_cluster_controller import cli, PROD
from mixture_optimization.campaign import Campaign
from mixture_optimization.campaign_inputs import source_identity


def main():
    campaign = Campaign(PROD)
    assert source_identity() == campaign.state['freeze']['source']
    # No worker/controller may still use the old NFS lock during relocation.
    active = subprocess.check_output(['squeue', '--noheader', '--user', str(os.getuid()),
                                      '--format=%j'], text=True).splitlines()
    assert not any(name.startswith('mix-') or name == 'filtered_controller' for name in active), active
    target = Path('/vast/alili/cs433-stage1-filtered/collector.lock')
    target.touch(exist_ok=True)
    lock = Path('results/.collect.lock')
    backup = Path('results/.collect.lock.nfs-backup')
    if lock.is_symlink():
        assert lock.resolve() == target
    else:
        if lock.exists():
            assert not backup.exists()
            lock.rename(backup)
        lock.symlink_to(target)
    print('Shared collector lock now on VAST:', lock.resolve(), flush=True)
    install_worker_cleanup()
    cli('retry', '--campaign', PROD,
        '--id', 'joint_mixture_filtered-P-3-2-0-r01-q-9efbd402e3836301830c-r01',
        '--submit', '--once')


if __name__ == '__main__':
    main()
