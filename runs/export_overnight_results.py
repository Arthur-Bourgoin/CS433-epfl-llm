"""Read-only compact export of screening artifacts, including failed attempts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main(root, output):
    state = json.loads((root / 'screening-workflow.json').read_text())
    current = {}
    for case in state['cases']:
        if case.get('parent_tag'):
            current[case['parent_tag']] = {'case': case['id'], 'phase': 'pretrain', 'state': case['stage']}
        for child in case.get('children', []):
            current[child['tag']] = {'case': case['id'], 'phase': 'sft', 'state': child['status'],
                                     'slot': child['slot'], 'q_id': child['q_id']}
    records = []
    for directory in sorted((root / 'executions').iterdir()):
        result_path = directory / 'results.json'
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text())
        config_path = directory / 'config.json'
        config = json.loads(config_path.read_text())
        verification = directory / 'verified.json'
        evidence_names = ['config.json', 'results.json', 'verified.json', 'frozen.json',
                          'evaluation.json', 'outputs.jsonl', 'recovery-attestation.json',
                          'pretraining_meta.json', 'checkpoint_meta.json']
        evidence = {name: {'path': str(directory / name), 'sha256': sha256(directory / name),
                          'bytes': (directory / name).stat().st_size}
                    for name in evidence_names if (directory / name).is_file()}
        fields = ['status', 'mode', 'error', 'benchmarks', 'parent', 'checkpoint', 'checkpoint_retention',
                  'dataset_fingerprints', 'tokenizer_fingerprints', 'benchmark_settings',
                  'pretrain_exposure', 'sft_exposure', 'sft_calibration', 'domain_losses',
                  'domain_loss_settings', 'compute_ledger', 'lineage_compute', 'planned_compute']
        record = {k: result.get(k) for k in fields}
        record.update(attempt_id=directory.name, config=config, current_assignment=current.get(directory.name),
                      evidence=evidence, verified=verification.exists(),
                      runtime={k: v for k, v in result.get('runtime', {}).items()
                               if k not in ['gpu_inventory', 'gpu_topology']},
                      stages={k: {f: v.get(f) for f in ['status', 'wall_seconds', 'started_at', 'finished_at']}
                              for k, v in result.get('stages', {}).items()})
        records.append(record)
    active_sft = [r for r in records if r['current_assignment'] and r['mode'] == 'sft']
    counts = Counter(r['current_assignment']['state'] for r in active_sft)
    result = {'exported_at': datetime.now(timezone.utc).isoformat(), 'cluster_root': str(root),
              'current_sft_result_states': dict(counts), 'all_attempts': records,
              'note': 'Historical failed attempts preserved. Reused comparisons are in screening-workflow.json. No new training/evaluation performed.'}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'records': len(records), 'current_sft_states': dict(counts), 'output': str(output)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.output)
