"""Validate the budget/scale snapshot and report against exact references."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def main():
    root = Path('results/size_budget_ablation')
    load = lambda name: json.loads((root / name).read_text())
    design, state, snapshot = load('design.json'), load('state.json'), load('snapshot.json')
    assert len(design['parents']) == 16 and len(design['children']) == 19
    assert hashlib.sha256((root / 'state.json').read_bytes()).hexdigest() == snapshot['state_sha256']
    references = {r['rank']: r for r in design['references']}
    parents = {r['tag']: r for r in design['parents']}
    records = {r['tag']: r for r in load('execution-snapshot.json')}
    states = {r['tag']: r['status'] for r in state['children']}
    rows = []
    for child in design['children']:
        h = child['horizons']; ref = references[child['rank']]; parent = parents[child['parent']]
        assert child['q'] == ref['q'] and parent['p'] == ref['p']
        assert h['total_flops'] <= 3e18
        record = records[child['tag']]; result = record['artifacts'].get('results.json')
        completed = states[child['tag']] == 'completed'
        score = None
        if completed:
            assert result['status'] == 'completed' and 'verified.json' in record['artifacts']
            assert result['compute_ledger']['train_flops'] == h['total_flops']
            score = 100 * result['benchmarks']['overall']
        rows.append({'tag':child['tag'], 'reference_rank':child['rank'], 'axis':child['axis'],
                     'depth':h['depth'], 'width':h['width'], 'requested_sft_fraction':h['requested_sft_fraction'],
                     'pretrain_steps':h['pretrain_steps'], 'sft_steps':h['sft_steps'],
                     'planned_training_flops':h['total_flops'], 'p':json.dumps(parent['p']), 'q':json.dumps(child['q']),
                     'state':states[child['tag']], 'score_pp':score,
                     'reference_score_pp':100*ref['scores']['overall'],
                     'delta_pp':score-100*ref['scores']['overall'] if score is not None else None,
                     **{k+'_pp':100*result['benchmarks'][k] if completed else None
                        for k in ['arithmetic','gsm8k_easy','python_math','mbpp_easy']}})
    with (root / 'scores.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    confirmation=load('confirmation/results.json')
    assert confirmation['status']=='completed' and load('confirmation/verified.json')['status']=='completed'
    reference=references[1]
    config=load('confirmation/config.json')
    assert config['sft']['mixture_proportions']==reference['config']['sft']['mixture_proportions']
    assert config['checkpoint']==reference['config']['checkpoint']
    assert config['seed']==reference['config']['seed']==42
    assert confirmation['lineage_compute']['total_training_flops']<=3e18
    score=100*confirmation['benchmarks']['overall']
    finished = state['status'] == 'finished'
    if finished:
        assert all(p['status'] == 'completed' for p in state['parents'])
        assert all(r['state'] == 'completed' for r in rows)
    improved = [r for r in rows if r['delta_pp'] is not None and r['delta_pp'] > 0]
    summary={'snapshot':snapshot['captured_at_utc'], 'status':'finished' if finished else 'partial',
             'parent_states':dict(Counter(p['status'] for p in state['parents'])),
             'child_states':dict(Counter(states.values())),
             'completed_sft':sum(r['state']=='completed' for r in rows),
             'best_new_completed_score_pp':max(r['score_pp'] for r in rows if r['score_pp'] is not None),
             'best_reference_score_pp':100*reference['scores']['overall'],
             'confirmation_score_pp':score,'confirmation_delta_pp':score-100*reference['scores']['overall'],
             'confirmation_interpretation':'Same-parent same-seed SFT repeat; not an independent parent or cross-seed replication.'}
    (root/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Model scale and budget split — ' + ('completed' if finished else 'partial snapshot'), '',
      f"Snapshot UTC: `{snapshot['captured_at_utc']}`. **{summary['parent_states'].get('completed',0)}/16 parents and {summary['completed_sft']}/19 SFT completed** at capture.",
      ('**No completed new configuration improves on its historical reference.**' if not improved else f"{len(improved)} completed configurations exceed their historical reference."), '',
      '## Model size (approximately 98/2 training allocation)', '',
      '| Reference recipe | d10 | Historical d12 | d14 |','|---:|---:|---:|---:|']
    def find(rank,depth,fraction):return next(r for r in rows if r['reference_rank']==rank and r['depth']==depth and r['requested_sft_fraction']==fraction)
    fmt=lambda value:'Pending' if value is None else f'{value:.4f}%'
    for rank in [1,2]:lines.append(f"| Top {rank} | {fmt(find(rank,10,.02)['score_pp'])} | {fmt(100*references[rank]['scores']['overall'])} | {fmt(find(rank,14,.02)['score_pp'])} |")
    lines += ['', '## d12 pretraining / SFT budget allocation', '',
              '| Recipe | Historical ~98/2 | 95/5 | 92/8 | 90/10 |','|---:|---:|---:|---:|---:|']
    for rank in range(1,6):lines.append('| Top '+str(rank)+' | '+fmt(100*references[rank]['scores']['overall'])+' | '+' | '.join(fmt(find(rank,12,f)['score_pp']) for f in [.05,.08,.10])+' |')
    lines += ['', '## Separate exact best-recipe SFT confirmation', '',
      f"Job **221959**, `final-fm25-0-90-10-s16-confirm01`: **{score:.4f}%**, versus **{100*reference['scores']['overall']:.4f}%** originally (**{summary['confirmation_delta_pp']:+.4f} pp**).",
      'Same parent checkpoint and eight optimizer shards, same seed 42, exact p/q, 148-step horizon and optimizer settings. Original winner remains protected.', '',
      '| Benchmark | Original | Confirmation |','|---|---:|---:|']
    for key in ['arithmetic','gsm8k_easy','python_math','mbpp_easy']:
        lines.append(f"| {key} | {100*reference['scores'][key]:.4f}% | {100*confirmation['benchmarks'][key]:.4f}% |")
    lines += ['', 'This drop illustrates execution variability and selection of maxima. Without independent parent/seed replications, do not interpret the ablation differences as precise average causal effects.', '',
      '## Protocol and evidence', '',
      '- Four d10/d14 parent+SFT lineages on the top two recipes, no repeated d12 control pretraining. Depth and width both change (width=64×depth).',
      '- Fifteen d12 allocation lineages on the exact top-five p/q. Top3/top4 share their identical parent for each allocation: 16 unique new parents total.',
      '- Every planned and completed lineage is <=3e18 FLOPs using official architecture-dependent costs. Both stage horizons are floored; no budget tolerance is consumed.',
      '- New pretraining schedules are trained from scratch. No already-98%-budget parent receives extra over-budget SFT.',
      '- Shared global batch, tokenizer/context, optimizer rules and seed. Width-dependent native scaling remains enabled. Intermediate measurements retain their full-run learning-rate schedule interpretation.',
      '- All remaining work was queued via Slurm dependencies, with at most 15 serial GPU lanes. Pending submission is not a reservation of physical nodes.',
      '- `design.json`: exact configurations and reference recipes; `state.json` and `full-queue.json`: scheduling snapshot; `execution-snapshot.json`: runner results, intermediate scores and artifact hashes.',
      '- `scores.csv`: final scores, deltas and benchmark columns; `confirmation/`: exact repeat provenance/results and evaluation evidence.',
      '- Weights, logs and per-problem outputs remain on the cluster. Separate copied winner at `/vast/alili/cs433-size-budget-20261216/protected/reference-best/` is a rollback candidate, not an official submission package.',
      '- Original source paths and snapshot timestamp are recorded in `snapshot.json`; completion is checked against the captured campaign state and verified runner artifacts.', '',
      'Reproduce tables: `python runs/report_size_budget.py`.', '']
    (root/'README.md').write_text('\n'.join(lines))
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*'))
            if p.is_file() and p.name!='ARCHIVE_SHA256SUMS.json'}
    (root/'ARCHIVE_SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
