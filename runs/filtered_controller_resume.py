"""Operational wrapper for the frozen campaign controller.

Keep the frozen scripts/ tree unchanged. The generic status view labels any
unsubmitted child of a terminal parent waiting_for_parent_review, even when
that parent's artifacts passed validation. Normalize only that verified case.
"""
from scripts import filtered_cluster_controller as controller


def install_worker_cleanup():
    """Wrap only submitted worker commands; preserve resources and algorithms."""
    import shlex
    from mixture_optimization.campaign_slurm import Slurm
    original_submit = Slurm.submit

    def submit(self, *args, **kwargs):
        original_run = self.run

        def run(argv):
            if argv[0] == 'sbatch' and '--wrap' in argv:
                argv = list(argv)
                index = argv.index('--wrap') + 1
                worker = shlex.split(argv[index])
                if not worker or worker[0] != 'exec':
                    raise ValueError('Unexpected worker command for cleanup wrapper')
                argv[index] = shlex.join(['exec', 'bash', 'runs/filtered_worker_with_cleanup.sh', *worker[1:]])
            return original_run(argv)

        self.run = run
        try:
            return original_submit(self, *args, **kwargs)
        finally:
            self.run = original_run

    Slurm.submit = submit


def normalize_waiting_children(view, requests=None):
    requests = requests or {}
    parents = {row['logical_id']: row for row in view['rows']}
    rows = []
    for row in view['rows']:
        parent = parents.get(row.get('parent_id'), {})
        if (row['status'] == 'waiting_for_parent_review'
                and row.get('attempt_id') is None
                and parent.get('status') == 'completed'
                and not parent.get('issues')):
            row = {**row, 'status': 'waiting'}
        operation = requests.get(row['logical_id'], 'train')
        if (row['status'] == 'failed' and
                (operation == 'retry' or operation.startswith('eval:')) and
                parent.get('status') == 'completed' and not parent.get('issues')):
            row = {**row, 'status': 'waiting'}
        rows.append(row)
    return {**view, 'rows': rows}


def main():
    install_worker_cleanup()
    original_status = controller.status
    controller.status = lambda campaign: normalize_waiting_children(
        original_status(campaign), campaign.state['requests'])
    original_write = controller.write_json

    def write_json(path, value):
        if path == controller.ROOT / 'workflow.json' and 'error' in value:
            # Archive the previous stopped controller error only when starting
            # this new job; preserve any new failure raised by this invocation.
            import os
            job = os.environ.get('SLURM_JOB_ID')
            if value.get('controller_jobs', [])[-1:] == [job] and not value.get('resume_wrapper_job') == job:
                value.setdefault('previous_errors', []).append(value.pop('error'))
                value['resume_wrapper_job'] = job
        original_write(path, value)

    controller.write_json = write_json
    controller.main()


if __name__ == '__main__':
    main()
