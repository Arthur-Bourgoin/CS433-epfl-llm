"""Queue the fixed backlog with 15 serial Slurm lanes and exact parent dependencies.

Existing workers and scientific files remain unchanged. The controller must have
exited before this script takes its lock and updates the durable submission ledger.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

from filelock import FileLock
from runs.size_budget_campaign import ROOT, validate
from scripts.run_experiment import write_json


def main():
    with FileLock(str(ROOT / 'controller.lock'), timeout=0):
        design = json.loads((ROOT / 'design.json').read_text())
        validate(design)
        path = ROOT / 'state.json'
        state = json.loads(path.read_text())
        backup = ROOT / f'state-before-full-queue-{os.environ["SLURM_JOB_ID"]}.json'
        assert not backup.exists()
        shutil.copyfile(path, backup)
        records = state['parents'] + state['children']
        assert all(r['status'] in ['submitted', 'completed', 'ready'] for r in records)
        assert not any(c['status'] == 'submitted' for c in state['children']), 'Review changed state before queueing'
        admitted = [p for p in state['parents'] if p.get('job')]
        assert len(admitted) <= 15
        lanes = [{'tail': p['job'], 'jobs': [p['job']]} for p in admitted]
        lanes += [{'tail': None, 'jobs': []} for _ in range(15-len(lanes))]
        parents = {p['tag']: p for p in state['parents']}
        queued = []

        def submit(item, parent, lane_index):
            lane = lanes[lane_index]
            directory = ROOT / 'executions' / item['tag']
            directory.mkdir(parents=True, exist_ok=True)
            assert not (directory / 'submission.json').exists(), 'Ambiguous prior submission: reconcile before retrying'
            write_json(directory / 'config.json', item['config'])
            write_json(directory / 'task.json', item)
            dependencies = []
            if lane['tail']:
                dependencies.append('afterany:' + lane['tail'])
            if not parent:
                dependencies.append('afterok:' + parents[item['parent']]['job'])
            argv = ['sbatch', '--parsable', '--partition=champollion', '--nodes=1', '--ntasks=1', '--exclusive',
                    '--gres=gpu:nvidia_a100-sxm4-80gb:8', '--cpus-per-task=64', '--mem=512G',
                    '--time=02:00:00' if parent else '--time=01:00:00', f'--chdir={Path.cwd()}',
                    f'--job-name={item["tag"]}', f'--output={directory}/slurm-%j.out', '--kill-on-invalid-dep=yes']
            if dependencies:
                argv.append('--dependency=' + ','.join(dependencies))
            argv += ['runs/slurm_size_budget_worker.sh', str(directory)]
            write_json(directory / 'submission.json', {'status': 'submitting', 'argv': argv})
            job = subprocess.check_output(argv, text=True).strip().split(';')[0]
            assert job.isdecimal()
            item.update(job=job, status='submitted', directory=str(directory))
            write_json(directory / 'submission.json', {'status': 'submitted', 'job': job, 'argv': argv})
            lane['tail'] = job; lane['jobs'].append(job)
            queued.append({'job': job, 'tag': item['tag'], 'dependencies': dependencies, 'lane': lane_index})
            state['queue_all'] = {'lanes': lanes, 'queued': queued, 'max_simultaneous_gpu_jobs': 15,
                                  'note': 'Pending jobs are queued, not node reservations. Original parent failure cancels dependent SFT.'}
            write_json(path, state)
            print('QUEUED', job, item['tag'], dependencies, flush=True)

        for item in state['parents']:
            if item['status'] == 'ready':
                index = min(range(15), key=lambda i: len(lanes[i]['jobs']))
                submit(item, True, index)
        for item in state['children']:
            if item['status'] != 'ready':
                continue
            parent_job = parents[item['parent']]['job']
            # Prefer its own parent's lane when equally short. All dependency
            # edges point to already submitted jobs, hence no dependency cycle.
            index = min(range(15), key=lambda i: (len(lanes[i]['jobs']), lanes[i]['tail'] != parent_job, i))
            submit(item, False, index)
        assert all(r['status'] != 'ready' for r in records)
        write_json(ROOT / 'full-queue.json', state['queue_all'])
        print('ALL_QUEUED', len(queued), flush=True)


if __name__ == '__main__':
    main()
