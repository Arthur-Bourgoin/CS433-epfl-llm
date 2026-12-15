"""Explicitly requested retries, using normal campaign recovery procedures."""
from runs.filtered_controller_resume import install_worker_cleanup
from scripts.filtered_cluster_controller import cli, PROD

install_worker_cleanup()
for logical in [
    'joint_mixture_filtered-P-4-1-0-r01-q-fed8c4d60089b3db3088-r02',
    'joint_mixture_filtered-P-3-1-1-r01-q-678c85a48664281f039a-r01',
]:
    cli('retry', '--campaign', PROD, '--id', logical, '--submit', '--once')
