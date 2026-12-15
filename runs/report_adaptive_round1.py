"""Validate round-1 archive and export round-only and cumulative rankings."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    root = Path('results/adaptive_mixture_round1')
    load = lambda path: json.loads((root / path).read_text())
    extension = load('batch/extension.json')
    state = load('production/campaign.json')
    combined = load('production/observations.json')
    round_rows = load('round1-observations.json')
    workflow = load('workflow.json')
    assert workflow['stage'] == 'finished' and not workflow.get('error')
    assert len(extension['parents']) == 6 and len(extension['children']) == len(round_rows) == 56
    ids = {r['experiment_id'] for r in extension['children']}
    assert {r['logical_experiment_id'] for r in round_rows} == ids
    rows = combined['observations']
    assert len(rows) == len({r['logical_experiment_id'] for r in rows}) == 824
    assert {r['logical_experiment_id']: r for r in rows if r['logical_experiment_id'] in ids} == {
        r['logical_experiment_id']: r for r in round_rows}
    assert len({r['parent_id'] for r in rows}) == 30
    assert (root / 'batch/extension.json').read_bytes() == (root / 'production/extension-adaptive-r01.json').read_bytes()
    for snapshot in [state['manifest'], *state['extensions']]:
        path = root / 'production' / snapshot['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == snapshot['sha256']
    new_ids = ids | {r['parent_id'] for r in extension['parents']}
    attempts = [a for a in state['attempts'] if a['logical_id'] in new_ids]
    assert len(attempts) == 62 and all(a['slurm_state'] == 'COMPLETED' for a in attempts)
    order = combined['source_order']

    def export(name, records):
        table = []
        for rank, r in enumerate(sorted(records, key=lambda x: x['scores_pp']['overall'], reverse=True), 1):
            row = {'rank': rank, **{k: r[k] for k in ['logical_experiment_id', 'parent_id', 'attempt_id', 'round', 'repeat_of']}}
            row.update({f'p_{k}': v for k, v in zip(order['pretraining'], r['p'])})
            row.update({f'q_{k}': v for k, v in zip(order['sft'], r['q'])})
            row.update({f'{k}_pp': v for k, v in r['scores_pp'].items()})
            table.append(row)
        with (root / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)

    export('scores_round1.csv', round_rows)
    export('scores_combined.csv', rows)
    top = sorted(rows, key=lambda r: r['scores_pp']['overall'], reverse=True)[:10]
    baseline = max(r['scores_pp']['overall'] for r in rows if r['round'] == 0)
    proposal = load('batch/proposal.json')
    summary = {'status': 'finished', 'batch_id': extension['batch_id'], 'round': extension['round'],
               'new_parent_executions': 6, 'new_sft_executions': 56, 'round_failures': 0,
               'cumulative_parents': 30, 'cumulative_valid_sft': 824, 'source_order': order,
               'best': {k: top[0][k] for k in ['logical_experiment_id', 'p', 'q', 'scores_pp']},
               'previous_best_pp': baseline, 'improvement_pp': top[0]['scores_pp']['overall'] - baseline,
               'cost': proposal['cost'], 'surrogate': proposal['surrogate'],
               'analysis_code_revision': 'fdeb888', 'controller_job': '219794'}
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['# Adaptive mixture optimization — round 1 completed', '',
             '**6 new parent executions + 56 SFT executions, all completed and validated; zero failed attempts in this round.**',
             '**Cumulative: 30 parents, 824 validated SFT observations.**', '',
             f"Best observed score: **{top[0]['scores_pp']['overall']:.4f}%**, up **{summary['improvement_pp']:.4f} percentage points** from Stage 1.",
             'The winning pretraining mixture is 100% FineMath, reusing an existing physical parent. Rankings are individual executions, including confirmations, not estimated recipe means.', '',
             '## Top 10, both rounds', '',
             '| Rank | Overall % | p: FineWeb / FineMath / CodeParrot (%) | MBPP Easy % | Python Math % | Arithmetic % | GSM8K Easy % | Round |',
             '|---:|---:|---|---:|---:|---:|---:|---:|']
    for i, r in enumerate(top, 1):
        s = r['scores_pp']
        p = ' / '.join(f'{100*v:g}' for v in r['p'])
        lines.append(f"| {i} | {s['overall']:.4f} | {p} | {s['mbpp_easy']:.2f} | {s['python_math']:.2f} | {s['arithmetic']:.2f} | {s['gsm8k_easy']:.2f} | {r['round']} |")
    lines += ['', '## Corresponding SFT mixtures', '',
              'Requested content-token shares (%). Magicoder and SmolTalk use the existing filtered aliases.', '',
              '| Rank | GSM8K | TinyGSM | MetaMathQA | MBPP | Magicoder | SmolTalk |', '|---:|---:|---:|---:|---:|---:|---:|']
    lines += ['| ' + str(i) + ' | ' + ' | '.join(f'{100*v:.4f}' for v in r['q']) + ' |' for i, r in enumerate(top, 1)]
    lines += ['', '## Batch and model review', '',
              '- Four exploratory new pretraining mixtures, two independent same-seed parent confirmations; 16 children on these parents, 32 new SFT mixtures on existing parents, eight SFT confirmations.',
              '- Exploratory selection: 25% Thompson sampling, 25% predicted mean, 50% empirical local refinement. Confirmation targets came from observed recipes.',
              '- Task C selected separable/strong; grouped mean RMSE about 3.409 pp. Nominal 90% intervals covered only 35.7–51.3% of held-out results. The local/confirmation allocation reflects this poor calibration.',
              '- Analysis/proposals used Task D revision `fdeb888` in a separate checkout. Training used the original frozen checkout and existing campaign extension mechanism.',
              '- Controller `219794` completed autonomously with concurrency 15, local cache cleanup and VAST collector output.', '',
              '## Files', '',
              '- `scores_round1.csv`: 56 new executions; `scores_combined.csv`: all 824 ranked executions.',
              '- `production/`: cumulative observations, campaign state, accepted manifest and registered extension; suitable as a self-contained input to the next Task C fit.',
              '- `round1-observations.json`: normalized new observations only.',
              '- `fit/`: fitted model, diagnostics, out-of-fold predictions and report; `batch/`: reviewed extension, proposal and report.',
              '- `workflow.json`: review decision, controller job and final statuses; `summary.json`: concise machine-readable summary.',
              '- The fit input is the unchanged Stage 1 export at `../filtered_mixture_campaign/production/observations.json`, not the cumulative 824-row export.',
              '- Full per-attempt logs, benchmark predictions and checkpoints remain on the cluster under `/vast/alili/cs433-stage1-filtered/production/` and the existing checkpoint store.', '',
              'Regenerate/check tables: `python runs/report_adaptive_round1.py`.', '']
    (root / 'README.md').write_text('\n'.join(lines))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS.json'}
    (root / 'SHA256SUMS.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print(f"Verified 62 completed executions, 824 cumulative observations; best {top[0]['scores_pp']['overall']:.4f}%")


if __name__ == '__main__':
    main()
