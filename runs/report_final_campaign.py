"""Validate final campaign audit and produce rankings, learning curves and dose-response tables."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def main():
    root = Path('results/final_sft_exploration')
    load = lambda name: json.loads((root / name).read_text())
    state, design, audit = load('state.json'), load('design.json'), load('audit-export.json')
    parents = {r['id']: r for r in state['parents']}
    tasks = {r['tag']: r for r in state['tasks']}
    assert state['status'] == 'finished'
    assert len(tasks) == 891 and all(r['status'] == 'completed' for r in tasks.values())
    assert len(parents) == 11 and sum(r['kind'] == 'new' for r in parents.values()) == 6
    assert all(r['status'] == 'completed' for r in parents.values())
    assert len(audit['executions']) == 899 and len(audit['evaluations']) == 1871
    assert all(e['verification']['status'] == 'completed' for e in audit['executions'])
    assert len({e['tag'] for e in audit['executions']}) == 899
    source_order = list(design['shared_panel'][0]['q']) # dimension check, not names
    assert len(source_order) == 6
    q_names = ['gsm8k', 'tinygsm', 'metamathqa', 'mbpp', 'magicoder_filtered', 'smoltalk_filtered']
    p_names = ['fineweb', 'finemath', 'codeparrot']
    executions = {e['tag']: e for e in audit['executions']}
    curve_rows, final_rows, baseline_rows = [], [], []
    for e in audit['evaluations']:
        summary = e['evaluation']['summary']
        task = tasks.get(e['tag'])
        parent_id = task['parent'] if task else executions[e['tag']]['task']['parent']
        parent = parents[parent_id]
        subsets = {k.split('/')[-1]: 100*v['accuracy'] for k, v in summary['subsets'].items()}
        assert abs(sum(subsets.values()) / 4 - 100*summary['final_score']) < 1e-10
        row = {'tag': e['tag'], 'parent': parent_id, 'parent_tag': parent['tag'], 'step': e['step'],
               'category': task['category'] if task else 'baseline', 'round_slot': task['slot'] if task else None,
               'overall_pp': 100*summary['final_score'], **{k+'_pp': v for k,v in subsets.items()},
               'train_flops': e['evaluation']['budget']['total_flops'],
               'mean_reported_tokens': e['prediction_summary']['mean_reported_tokens'],
               'missing_extraction': e['prediction_summary']['missing_or_empty_extraction'],
               **{'p_'+k: v for k,v in zip(p_names,parent['p'])},
               **{'alias_'+k: v for k,v in parent['aliases'].items()},
               **{'q_'+k: v for k,v in zip(q_names,task['q'] if task else [None]*6)}}
        assert row['train_flops'] <= 3e18
        if e['step'] == 0:
            baseline_rows.append(row)
        else:
            curve_rows.append(row)
            if e['step'] == 148:
                final_rows.append(row)
    assert len(final_rows) == 891 and len(curve_rows) == 1869 and len(baseline_rows) == 2
    assert len({r['tag'] for r in final_rows}) == 891
    final_rows.sort(key=lambda r: (-r['overall_pp'],r['tag']))
    curve_rows.sort(key=lambda r: (r['parent'],r['round_slot'],r['step']))
    def csv_write(name, rows):
        with (root / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)
    csv_write('scores_final.csv', final_rows)
    csv_write('learning_curves.csv', curve_rows)
    csv_write('parent_baselines.csv', baseline_rows)
    csv_write('mbpp_sweep.csv', [r for r in curve_rows if r['category'] == 'mbpp_sweep'])
    best_by_parent = [next(r for r in final_rows if r['parent']==key) for key in parents]
    csv_write('best_by_parent.csv', sorted(best_by_parent,key=lambda r:-r['overall_pp']))
    stages={}
    for e in audit['executions']:
        if e['result']:
            for stage in e['result']['compute_ledger']['stages']:
                if stage['uid'] in stages:
                    assert stages[stage['uid']] == stage
                stages[stage['uid']] = stage
    inherited={s['uid'] for p in design['parents'] if p['kind']=='existing' for s in p['verified_identity']['ledger']['stages']}
    incremental=sum(s['flops'] for uid,s in stages.items() if uid not in inherited)
    curve_groups={}
    for r in curve_rows:curve_groups.setdefault(r['tag'],[]).append(r)
    with_intermediate=[v for v in curve_groups.values() if len(v)>1]
    early=sum(max(r['overall_pp'] for r in v if r['step']<148) > next(r['overall_pp'] for r in v if r['step']==148) for v in with_intermediate)
    expected_steps={tag:set(t['steps'])|{148} for tag,t in tasks.items()}
    assert all({r['step'] for r in v}==expected_steps[tag] for tag,v in curve_groups.items())
    summary={'status':'finished','new_parents':6,'reused_parents':5,'sft_completed':891,'failed':0,
             'intermediate_evaluations':978,'baseline_evaluations':2,'official_evaluations_total':1871,
             'runs_with_intermediate_evaluation':len(with_intermediate),'runs_with_an_earlier_score_strictly_above_final':early,
             'distinct_q':len({t['q_id'] for t in tasks.values()}),'best_final':final_rows[0],
             'best_intermediate':max((r for r in curve_rows if r['step']<148),key=lambda r:r['overall_pp']),
             'incremental_recorded_training_flops':incremental,
             'evaluation_flops':sum(e['evaluation']['summary']['inference_flops_per_problem']*638 for e in audit['evaluations']),
             'compute_note':'Training counts new parent and SFT stage UIDs once; inherited stages excluded. Evaluation compute is reported separately.',
             'step_note':'Intermediate checkpoints share the 148-step learning-rate schedule; not equivalent to separately trained shorter horizons.'}
    write=lambda name,value:(root/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    write('analysis_summary.json',summary)
    protected=root/'protected'/final_rows[0]['tag']/'SHA256SUMS.json'
    assert protected.exists()
    lines=['# Final global SFT exploration — completed','',
      '**6 new pretrained parents + 5 reused parents; 891/891 SFT runs completed; zero failed runs.**',
      '**891 final + 978 intermediate + 2 baseline = 1,871 complete official evaluations.**','',
      'All score rows have 638 benchmark predictions, matching subset counts/scores and within-budget ledgers checked during export. The controller reached `finished`.',
      '', '## Best final checkpoints', '',
      '| Rank | Overall % | Parent | FW / FM / CP (%) | MBPP SFT % | Arithmetic % | GSM8K Easy % | Python Math % | MBPP Easy % |',
      '|---:|---:|---|---|---:|---:|---:|---:|---:|']
    for i,r in enumerate(final_rows[:10],1):
        p=' / '.join(f'{r["p_"+k]*100:g}' for k in p_names)
        lines.append(f"| {i} | {r['overall_pp']:.4f} | {r['parent']} | {p} | {100*r['q_mbpp']:.4f} | {r['arithmetic_pp']:.2f} | {r['gsm8k_easy_pp']:.2f} | {r['python_math_pp']:.2f} | {r['mbpp_easy_pp']:.2f} |")
    b=final_rows[0]
    lines += ['', f"Winner: `{b['tag']}`, **{b['overall_pp']:.4f}%**; its protected checkpoint is under `/vast/alili/cs433-final-20261216/protected/{b['tag']}/model_000148.pt`.",
      'The top two differ by less than 0.01 percentage point; this is an observed validation ranking, not evidence of a reproducible recipe advantage.', '',
      '## Design and preservation of the recipe', '',
      '- New parents use FineWeb raw score ≥2, FineMath native score ≥4.21875, unfiltered CodeParrot. Exact alias/fingerprint and file stamps are in `design.json`.',
      '- Six new p: 0/90/10, 0/85/15, 0/75/25, 0/70/30, 5/95/0, 5/75/20. Existing parents retain their exact original data and checkpoint identities.',
      '- Same architecture, tokenizer, 7,246-step pretraining, 148-step SFT, optimizer warm-start, seed 42, calibrated content mixture and capped crop-compensated pretraining.',
      '- 81 executions per parent: 8 strong, 8 local, 13 explicit MBPP sweep points, 8 interpolations, 36 global, 4 replacement/ablation controls and 4 repeats. The 13-point requested sweep makes 81 rather than the nominal 80.',
      '- First 40 recipes are shared. The historical q03 is preserved exactly and is distinct from the rounded 0.6631 MBPP sweep point. Global candidates cover the simplex; pure SmolTalk excluded from new maximin selections.',
      '- Previously evaluated mixtures were rerun when needed for the new learning curves, explicitly labeled in `design.json`; no new pretraining was duplicated.',
      '- Only snapshot selection was added to `chat_sft.py` and passed through the runner. Intermediate evaluation runs after the 148-step training finishes, in separate read-only evaluator processes. Official solver/protocol unchanged.',
      '- Two physical parents have the detailed seven-recipe panel at 0/10/20/35/50/75/100/125/148. Step 0 is measured once per parent. All first-40 SFTs receive at least 50/100/148.', '',
      '## Learning-curve evidence', '',
      f"{len(with_intermediate)} runs have intermediate measurements; **{early}** have an earlier observed score strictly above their final score. This is descriptive within-run selection, not a significance test.",
      f"Best intermediate: **{summary['best_intermediate']['overall_pp']:.4f}%**, `{summary['best_intermediate']['tag']}`, step {summary['best_intermediate']['step']}.",
      'The global final maximum exceeds the global intermediate maximum, but mixtures can have different trajectories. An intermediate from a 148-step schedule does not establish the result of a standalone shorter schedule.',
      'No conditional 95/5, 90/10, 99/1 or 99.5/0.5 budget allocation experiment was launched in this campaign.', '',
      '## Archive and reproduction', '',
      '- `scores_final.csv`: all 891 final scores, exact p/q, source aliases and per-benchmark results.',
      '- `learning_curves.csv`: all 1,869 SFT checkpoint evaluations; `parent_baselines.csv`: the two base checkpoints.',
      '- `mbpp_sweep.csv`: exact controlled dose-response data; `best_by_parent.csv`: final checkpoint winners by parent.',
      '- `audit-export.json`: configs, optimizer/checkpoint provenance, compute ledgers, exposure, calibration, domain losses, intermediate metadata, and SHA256 hashes of evaluation/prediction artifacts.',
      '- `observations.json`, `state.json`, `design.json`, `summary.json`: original cluster exports. `analysis_summary.json` is the independently checked archive summary.',
      '- `protected/`: protected-candidate metadata and checksums. Weights and optimizer tensors remain on the cluster; per-attempt logs and all per-problem outputs remain under `/vast/alili/cs433-final-20261216/executions/`.',
      '- Intermediate retention keeps the best intermediate and final checkpoint per run; metadata and evaluation artifacts persist for removed intermediate payloads.',
      '- Selection compute for archived dataset classifiers is separate from the 3e18 training budget. Incremental study training and evaluation FLOPs are reported separately in `analysis_summary.json`.',
      '- Completed launch/validation logs are in `logs/`. No failed score is replaced by zero.', '',
      'Rebuild and verify: `python runs/report_final_campaign.py`.', '']
    (root/'README.md').write_text('\n'.join(lines))
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file() and p.name!='ARCHIVE_SHA256SUMS.json'}
    write('ARCHIVE_SHA256SUMS.json',hashes)
    print(json.dumps({k:summary[k] for k in ['status','sft_completed','distinct_q','official_evaluations_total',
          'runs_with_intermediate_evaluation','runs_with_an_earlier_score_strictly_above_final','incremental_recorded_training_flops']},indent=2))


if __name__=='__main__':main()
