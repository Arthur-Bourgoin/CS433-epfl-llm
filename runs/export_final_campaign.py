"""Read-only audit export of final campaign checkpoints, curves and runner results."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def export(root):
    state = json.loads((root / 'state.json').read_text())
    assert state['status'] == 'finished'
    assert len(state['tasks']) == 891 and all(t['status'] == 'completed' for t in state['tasks'])
    assert all(p['status'] == 'completed' for p in state['parents'])
    records, evaluations = [], []
    for directory in sorted((root / 'executions').iterdir()):
        task = json.loads((directory / 'task.json').read_text())
        verification = json.loads((directory / 'verified.json').read_text())
        assert verification['status'] == 'completed'
        config_path = directory / 'config.json'
        result_path = directory / 'results.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        if result:
            assert result['status'] == 'completed' and not result.get('error')
            assert result['lineage_compute']['within_training_budget']
            assert result['lineage_compute']['total_training_flops'] <= 3e18
            assert verification['config_sha256'] == sha256(config_path)
        record = {'tag': directory.name, 'task': task, 'verification': verification,
                  'config': json.loads(config_path.read_text()) if config_path.exists() else None,
                  'result': {k: result.get(k) for k in ['status', 'mode', 'benchmarks', 'parent', 'compute_ledger',
                    'lineage_compute', 'planned_compute', 'domain_losses', 'domain_loss_settings',
                    'tokenizer_fingerprints', 'dataset_fingerprints', 'benchmark_settings',
                    'pretrain_exposure', 'sft_exposure', 'sft_calibration', 'checkpoint_retention']} if result else None,
                  'runtime': {k: v for k, v in result.get('runtime', {}).items()
                              if k not in ['gpu_inventory', 'gpu_topology']} if result else None,
                  'evidence': {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size, 'cluster_path': str(p)}
                               for p in [config_path, result_path, directory / 'verified.json', directory / 'submission.json'] if p.exists()}}
        retention = directory / 'payload-retention.json'
        if retention.exists():
            record['payload_retention'] = json.loads(retention.read_text())
        records.append(record)
        for file in sorted([*(directory.glob('eval-*/evaluation.json')), *(directory.glob('evaluation.json'))]):
            evaluation = json.loads(file.read_text())
            assert evaluation['budget']['within_budget'] and evaluation['summary']['num_problems'] == 638
            predictions = file.parent / 'outputs.jsonl'
            counts, lengths, missing, over = {}, [], 0, 0
            with predictions.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    subset = counts.setdefault(row['subset'], {'n': 0, 'correct': 0})
                    subset['n'] += 1; subset['correct'] += bool(row['correct'])
                    lengths.append(row['tokens'])
                    missing += row.get('extracted') in (None, '')
                    over += bool(row.get('over_allowance'))
            assert sum(v['n'] for v in counts.values()) == 638
            for name, values in evaluation['summary']['subsets'].items():
                actual = counts[name.split('/')[-1]]
                assert actual['n'] == values['n']
                assert abs(actual['correct'] / actual['n'] - values['accuracy']) < 1e-12
            checkpoint_step = int(evaluation['model'].rsplit(':', 1)[1])
            metadata = file.parent / 'metadata.json'
            evaluations.append({'tag': directory.name, 'step': 0 if task.get('baseline') else checkpoint_step,
                'checkpoint_step': checkpoint_step, 'evaluation': evaluation,
                'metadata': json.loads(metadata.read_text()) if metadata.exists() else None,
                'prediction_summary': {'subsets': counts, 'mean_reported_tokens': sum(lengths) / len(lengths),
                    'max_reported_tokens': max(lengths), 'missing_or_empty_extraction': missing, 'over_allowance': over,
                    'note': 'tokens is the evaluator-reported count; not asserted to be generated-only response length'},
                'evidence': {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size, 'cluster_path': str(p)}
                             for p in [file, predictions, metadata] if p.exists()}})
    assert len(records) == 899
    assert len(evaluations) == 891 + 978 + 2
    output = {'cluster_root': str(root), 'executions': records, 'evaluations': evaluations,
              'note': 'Predictions and checkpoint tensors stay on cluster; hashes and audit summaries archived here.'}
    path = root / 'audit-export.json'
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(f'Verified {len(records)} executions and {len(evaluations)} complete official evaluations; {path.stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    export(parser.parse_args().root)
