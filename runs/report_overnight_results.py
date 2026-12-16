"""Validate overnight export and report completed comparisons and unresolved work."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def main():
    root = Path('results/overnight_controlled')
    load = lambda path: json.loads((root / path).read_text())
    state = load('screening-workflow.json')
    comparisons = load('screening-comparisons.json')['comparisons']
    attempts = load('attempt-export.json')['all_attempts']
    reference = load('reference-campaign/observations.json')
    counts = Counter(ch['status'] for case in state['cases'] for ch in case.get('children', []))
    assert counts == {'reused': 79, 'completed': 421, 'failed': 80}
    assert len(reference['observations']) == 920
    assert sum(r['round'] == 2 for r in reference['observations']) == 96
    assert load('existing-workflow.json')['stage'] == 'finished'
    assert len(comparisons) == 17
    assert not (root / 'dataset-freeze.json').exists()
    current = [r for r in attempts if r['current_assignment'] and r['mode'] == 'sft']
    successful = [r for r in current if r['current_assignment']['state'] == 'completed']
    assert len(successful) == 421 and all(r['verified'] and r['status'] == 'completed' for r in successful)
    assert all(r['lineage_compute']['within_training_budget'] and r['lineage_compute']['total_training_flops'] <= 3e18 for r in successful)
    best = max(successful, key=lambda r: r['benchmarks']['overall'])
    assert (root / 'protected/new-candidates' / best['attempt_id'] / 'SHA256SUMS.json').exists()
    scores = []
    for row in sorted(successful, key=lambda r: -r['benchmarks']['overall']):
        config = row['config']
        case = next(c for c in state['cases'] if c['id'] == row['current_assignment']['case'])
        scores.append({'case': case['id'], 'attempt_id': row['attempt_id'], 'slot': row['current_assignment']['slot'],
                       'source_changed': case['source'], 'variant': case['label'], 'p': json.dumps(case['p']),
                       'q': json.dumps(config['sft']['mixture_proportions'], sort_keys=True),
                       **{k + '_pp': 100*v for k, v in row['benchmarks'].items()}})
    with (root / 'screening_scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(scores)
    paired = [{k: row[k] for k in ['case', 'reference', 'paired_n', 'wins', 'losses']} |
              {f'mean_{k}_pp': v for k, v in row['mean'].items()} |
              {f'median_{k}_pp': v for k, v in row['median'].items()} for row in comparisons]
    with (root / 'paired_comparisons.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(paired)
    summary = {'status': 'partial; overnight window ended', 'new_existing_parent_sft': 96,
               'screening_new_sft_completed': 421, 'screening_reused': 79, 'screening_sft_failed': 80,
               'matched_filter_comparisons': 17, 'reference_collection_observations': 920,
               'best_screening_attempt': best['attempt_id'], 'best_scores_pp': {k: 100*v for k,v in best['benchmarks'].items()},
               'historical_attempt_states': dict(Counter(f"{r['mode']}:{r['status']}" for r in attempts)),
               'dataset_collection_frozen': False, 'campaign3_launched': False, 'bayesian_batches_launched': False,
               'unresolved_failure': '80 current SFT executions rejected by domain-validation-cache compatibility checks; attempted fix did not resolve it',
               'selection_note': 'FineMath25 promising across shares and an independent pure-FM parent pair, but no final D* selection was made before cutoff.'}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['# Overnight controlled filtering — partial final results', '',
             '**96/96 existing-parent SFTs completed; 421 new screening SFTs completed; 79 reused comparisons; 80 SFTs unresolved.**',
             '**No D* frozen, no Campaign 3 grid launched, no new Bayesian acquisition batch launched.**', '',
             'The overnight decision was deferred at the 04:30 cutoff on December 16. No jobs were active at the final December 16 afternoon status check.', '',
             '## Best observed screening checkpoint', '',
             f"**{100*best['benchmarks']['overall']:.4f}%** — `{best['attempt_id']}`.",
             'Pretraining: **0% FineWeb / 80% FineMath filtered at native score ≥3.6875 / 20% CodeParrot**.',
             'The threshold retained approximately 75.83% of reference capped capacity before rebuild. This is a checkpoint maximum, not the winning filter by mean paired performance.', '',
             '| Benchmark | Accuracy |', '|---|---:|']
    lines += [f'| {k} | {100*v:.4f}% |' for k,v in best['benchmarks'].items()]
    lines += ['', 'The original 37.4921% candidate, the 44.4904% reference-parent transfer and strong screening candidates have protected copies on the cluster. The archive contains their metadata/checksums, not weight payloads.', '',
              '## Matched filtering results', '',
              'Each row compares the same 18 distinct SFT recipes with its reference. Differences are percentage points. These are correlated children on shared parents, not 18 independent pretraining replications.', '',
              '| Treatment | Reference | Mean Δ | Median Δ | Wins / losses |', '|---|---|---:|---:|---:|']
    lines += [f"| {r['case']} | {r['reference']} | {r['mean']['overall']:+.3f} | {r['median']['overall']:+.3f} | {r['wins']} / {r['losses']} |" for r in comparisons]
    lines += ['', 'FineMath25 retains about 26.69% capped mass (native threshold 4.21875). It improved mean scores at FM shares 100%, 80% and 60%, and on an independent pure-FM confirmation pair. This supports further review, not a retroactive claim that D* or the main grid ran.', '',
              '## Failures and scientific limitations', '',
              '- Seven completed parent computations initially ended with NFS shell `Stale file handle` errors. Explicit recovery checked weights, all eight optimizer shards, dataset/tokenizer identities, ledger and payload hashes; original failed Slurm evidence was retained.',
              '- Four recovered parents still could not admit compatible SFT runs: FineWeb ≥3 at 5/95/0 and 10/90/0, CodeParrot ≥1.75 and ≥2 at 0/90/10. All 20 children for each failed on `Reuse requires the original domain validation builds and settings`. The operational fix was insufficient; those 80 results are not successful observations.',
              '- Early domain-loss probes used treatment-specific corpora; later ones used fixed reference corpora. Do not pool those losses as if measured on the same documents. Official benchmark settings remained common. Exact per-attempt settings are exported.',
              '- Reference-collection Task C fit covers 920 compatible observations only. Screening records have different dataset identities and were not pooled into that fit. No new-collection surrogate was fit.',
              '- Size-matched random-retention controls and combined-filter trials were not executed. The 35-point grid is an unlaunched backlog. Independent pure-FM filter confirmation used seed 42, measuring execution rather than cross-seed variability.',
              '- `HANDOFF.md` is the scheduled morning snapshot; this README and `summary.json` explicitly report final unresolved failures. A controller label `current_backlog_complete` includes terminal failures and does not mean every planned experiment succeeded.', '',
              '## Archive layout', '',
              '- `attempt-export.json`: all 540 direct runner attempts, including historical failures; exact configs, scores, lineage, exposure, runtime and cluster artifact hashes.',
              '- `screening_scores.csv`: 421 successful new screening executions. Reused results remain in `screening-workflow.json` / `screening-comparisons.json`.',
              '- `paired_comparisons.csv`: all 17 completed matched comparisons and benchmark deltas.',
              '- `reference-campaign/`: 920-observation export, campaign state, accepted manifest and extensions.',
              '- `analysis/`, `prepared/`, `retention.csv`, `exposure-curves.svg`: native-score provenance, official-token capacities, thresholds/ties, exact prepared manifests and rank effects.',
              '- `panel.json`, `filter-confirmation-plan.json`, `grid-backlog.json`: fixed recipes, confirmation plan and deferred grid.',
              '- `parent-recovery.json`, state backups and `screening-workflow.json`: recovery and scheduling history.',
              '- `protected/`: protected candidate provenance/checksums; `reevaluations/`: two exact checkpoint reevaluations reproduced outputs and correctness.',
              '- Full checkpoints, optimizer states, logs and per-question prediction files remain under `/vast/alili/cs433-overnight-20261215/` and `/vast/alili/cs433-stage1/`.', '',
              'Rebuild/check tables: `python runs/report_overnight_results.py`. Site-specific launch/recovery scripts are historical execution records, not commands to rerun blindly.', '']
    (root / 'README.md').write_text('\n'.join(lines))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'ARCHIVE_SHA256SUMS.json'}
    (root / 'ARCHIVE_SHA256SUMS.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
