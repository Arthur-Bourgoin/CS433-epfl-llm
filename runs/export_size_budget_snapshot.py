"""Read-only timestamped snapshot; no campaign/controller state modification."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from scripts.experiment_checkpoints import sha256

ROOT = Path('/vast/alili/cs433-size-budget-20261216')
CONFIRMATION = Path('/vast/alili/cs433-final-20261216/confirmations/final-fm25-0-90-10-s16-confirm01')


def main():
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT / 'exports' / timestamp
    output.mkdir(parents=True, exist_ok=False)
    state_bytes = (ROOT / 'state.json').read_bytes()
    state = json.loads(state_bytes)
    (output / 'state.json').write_bytes(state_bytes)
    for name in ['design.json', 'full-queue.json']:
        shutil.copyfile(ROOT / name, output / name)
    records = []
    for item in state['parents'] + state['children']:
        directory = ROOT / 'executions' / item['tag']
        record = {'tag': item['tag'], 'state_at_snapshot': item['status'], 'job': item.get('job'), 'artifacts': {}}
        for name in ['config.json', 'results.json', 'verified.json', 'curve.json', 'submission.json', 'task.json']:
            path = directory / name
            if path.exists():
                record['artifacts'][name] = json.loads(path.read_text())
        record['evaluations'] = []
        for path in sorted(directory.glob('eval-*/evaluation.json')):
            record['evaluations'].append({'step': int(path.parent.name.split('-')[1]),
                                          'evaluation': json.loads(path.read_text())})
        evidence = {}
        for path in [directory / 'evaluation.json', directory / 'outputs.jsonl', *directory.glob('eval-*/outputs.jsonl')]:
            if path.is_file() and (directory / 'verified.json').exists():
                evidence[str(path.relative_to(directory))] = {'sha256': sha256(path), 'bytes': path.stat().st_size, 'path': str(path)}
        record['evidence'] = evidence
        records.append(record)
    (output / 'execution-snapshot.json').write_text(json.dumps(records, indent=2) + '\n')
    confirmation = output / 'confirmation'
    confirmation.mkdir()
    for path in CONFIRMATION.iterdir():
        if path.is_file() and path.suffix == '.json':
            shutil.copyfile(path, confirmation / path.name)
    assert (confirmation / 'verified.json').exists()
    predictions = CONFIRMATION / 'outputs.jsonl'
    evidence = {'source': str(CONFIRMATION), 'outputs_sha256': sha256(predictions),
                'outputs_records': sum(bool(line.strip()) for line in predictions.open())}
    assert evidence['outputs_records'] == 638
    (confirmation / 'evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    (output / 'snapshot.json').write_text(json.dumps({'captured_at_utc': timestamp,
        'state_sha256': sha256(output / 'state.json'), 'cluster_root': str(ROOT),
        'note': 'Campaign state captured first; live runner artifacts can be later. Completed comparisons require completed state and verified artifacts.'}, indent=2) + '\n')
    print(output, flush=True)


if __name__ == '__main__':
    main()
