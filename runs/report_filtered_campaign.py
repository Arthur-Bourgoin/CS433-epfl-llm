"""Verify archived completion evidence and export a compact campaign report."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def main():
    root = Path('results/filtered_mixture_campaign')
    load = lambda path: json.loads((root / path).read_text())
    observations = load('production/observations.json')
    state = load('production/campaign.json')
    review = load('production/all-autonomous-review.json')
    capacity = load('production/capacity.json')
    assert load('workflow.json')['stage'] == 'finished'
    assert review['passed'] is True
    rows = observations['observations']
    assert len(rows) == len({r['logical_experiment_id'] for r in rows}) == 768
    assert len({r['parent_id'] for r in rows}) == 24
    assert Counter(r['tranche'] for r in rows) == {'mandatory': 648, 'optional': 120}
    assert observations['campaign_id'] == 'joint_mixture_filtered'
    assert observations['design_id'] == 'stage1-2fe5b0541c1773027fa8'
    assert len(review['attempts']) == 792
    assert len(load('smoke/observations.json')['reduced_pilot_observations']) == 2
    sorted_rows = sorted(rows, key=lambda r: r['scores_pp']['overall'], reverse=True)
    compact = []
    for row in sorted_rows:
        value = {k: row[k] for k in ['logical_experiment_id', 'parent_id', 'attempt_id', 'scoring_attempt_id', 'tranche']}
        value.update({f'p_{k}': v for k, v in zip(observations['source_order']['pretraining'], row['p'])})
        value.update({f'q_{k}': v for k, v in zip(observations['source_order']['sft'], row['q'])})
        value.update({f'{k}_pp': v for k, v in row['scores_pp'].items()})
        compact.append(value)
    with (root / 'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(compact[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(compact)
    best = sorted_rows[0]
    failures = [a for a in state['attempts'] if a['slurm_state'] != 'COMPLETED']
    summary = {'campaign_id': observations['campaign_id'], 'design_id': observations['design_id'],
               'parents': 24, 'valid_sft_observations': len(rows), 'mandatory': 648, 'optional': 120,
               'best_observation': {k: best[k] for k in ['logical_experiment_id', 'p', 'q', 'scores_pp']},
               'attempts_by_phase_and_state': dict(Counter(f"{a['phase']}:{a['slurm_state']}" for a in state['attempts'])),
               'historical_noncompleted_attempts': len(failures), 'exclusions': len(observations['exclusions']),
               'source_order': observations['source_order'], 'exploration_compute': observations['exploration_compute']}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['# Filtered mixture campaign — completed', '',
             '**24 pretrained parents and 768 validated SFT observations (648 mandatory + 120 optional).**', '',
             'Campaign `joint_mixture_filtered`; design `stage1-2fe5b0541c1773027fa8`.',
             'All production observations passed the existing recipe, lineage, dataset, tokenizer and official benchmark checks. The final autonomous review passed and the workflow reached `finished`.', '',
             '## Best observed result', '',
             f"**{best['scores_pp']['overall']:.4f}%** overall validation score. This is the best observed experiment, not a fitted mixture optimum.",
             f"Experiment: `{best['logical_experiment_id']}`.", '',
             '| Pretraining source | Requested share |', '|---|---:|']
    lines += [f'| {name} | {100 * weight:.2f}% |' for name, weight in zip(observations['source_order']['pretraining'], best['p'])]
    lines += ['', '| SFT source | Requested share |', '|---|---:|']
    lines += [f'| {name} | {100 * weight:.4f}% |' for name, weight in zip(observations['source_order']['sft'], best['q'])]
    lines += ['', '## Prepared capacities', '',
              'Official tokenizer, BOS-inclusive train tokens; capped mass uses `min(length, context_length + 1)`.', '',
              '| Alias | Train documents | Raw tokens | Capped tokens | Fingerprint |', '|---|---:|---:|---:|---|']
    lines += [f"| {alias} | {r['document_count']:,} | {r['tokens']:,} | {r['capped_tokens']:,} | `{r['fingerprint']}` |" for alias, r in capacity['sources'].items()]
    lines += ['', '## Evidence and recovery', '',
              '- `production/observations.json`: all normalized observations, exposure, compute accounting and historical exclusions; scores are in percentage points.',
              '- `scores.csv`: flat table of all 768 scores and requested pretraining/SFT proportions.',
              '- `production/campaign.json`: all attempt/job IDs, frozen input/code identities, requests and checkpoint retention state.',
              '- `production/*review.json`: preflight, pilot and final checks; `smoke/` contains the separate reduced pilot.',
              '- `workflow.json` and `collection-recovery.json`: orchestration history and collector recovery.',
              '- Historical failed attempts remain recorded. Compiler-cache storage failures were retried; collector failures after completed training were recovered by evaluation-only jobs using existing checkpoints.',
              '- Compiler caches became local per job/rank with cleanup. Collector output moved from NFS to `/vast/alili/cs433-stage1-filtered/checkout-results`, with a regular file lock. The intermediate lock-file symlink solution failed and was superseded.',
              '- Concurrency increased from 10 to 15 admitted jobs. Slurm accounting used the documented `scontrol` fallback; host RSS is not asserted when unavailable.',
              '- Scientific code stayed frozen throughout execution. Site orchestration changes are under `runs/`; original controller and tests are included for reproducibility.',
              '- Per-attempt full logs, predictions and evaluation JSON remain on the cluster in `/vast/alili/cs433-stage1-filtered/production/`. Parent checkpoints and the retained top-20 SFT payloads remain in the campaign checkpoint store.', '',
              'Regenerate and validate this report: `python runs/report_filtered_campaign.py`.', '']
    (root / 'README.md').write_text('\n'.join(lines))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS.json'}
    (root / 'SHA256SUMS.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
