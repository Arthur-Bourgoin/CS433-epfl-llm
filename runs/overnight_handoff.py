"""Read-only report: capacities, paired filtering, historical output diagnostics."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import shutil
from scripts.experiment_checkpoints import sha256
from datetime import datetime
from filelock import FileLock, Timeout
from mixture_optimization.campaign_slurm import Slurm
from scripts.run_experiment import write_json

ROOT=Path('/vast/alili/cs433-overnight-20261215')
PROD=Path('/vast/alili/cs433-stage1-filtered/production')


def main():
    obs=json.loads((PROD/'observations.json').read_text())['observations']
    best=max(obs,key=lambda r:r['scores_pp']['overall'])
    # Protect any improved historical-parent SFT produced overnight independently
    # from campaign top-k cleanup. The initial candidate remains untouched.
    protected=ROOT/'protected'/'new-candidates'/best['attempt_id']
    if not protected.exists() and Path(best['checkpoint']).is_file():
        protected.mkdir(parents=True)
        source=Path(best['checkpoint']).parent
        for file in source.iterdir():
            if file.is_file():shutil.copyfile(file,protected/file.name)
        assert sha256(protected/Path(best['checkpoint']).name)==sha256(Path(best['checkpoint']))
        (protected/'candidate.json').write_text(json.dumps(best,indent=2)+'\n')
    diagnostics={}
    cp=[r for r in obs if r['p']==[.2,.2,.6] and r['q_id']=='q-4a8396369515e7c474c6']
    answer_maps=[]
    for r in cp:
        path=PROD/r['scoring_attempt_id']/'outputs.jsonl'
        outputs=[json.loads(line) for line in path.open()]
        arithmetic=[x for x in outputs if x['subset']=='arithmetic']
        answer_maps.append((r,{x['id']:x for x in arithmetic}))
    diagnostics['cp_heavy_reproducibility']=[{'attempt':r['attempt_id'],'parent':r['parent_attempt_id'],
        'score':r['scores_pp']['arithmetic'],'correct':sum(x['correct'] for x in m.values()),
        'missing_extraction':sum(x.get('extracted') is None for x in m.values()),
        'tokens_mean':statistics.mean(x['tokens'] for x in m.values()),
        'over_allowance':sum(x.get('over_allowance',False) for x in m.values())} for r,m in answer_maps]
    if len(answer_maps)>1:
        a=answer_maps[0][1]
        diagnostics['arithmetic_pair_changes']=[{'other':r['attempt_id'],
          'changed_outputs':sum(a[k]['output']!=m[k]['output'] for k in a),
          'changed_correctness':sum(a[k]['correct']!=m[k]['correct'] for k in a),
          'note':'Distinct SFT weights; this does not isolate parser effects or pretraining variability.'} for r,m in answer_maps[1:]]
    outputs=[json.loads(line) for line in (PROD/best['scoring_attempt_id']/'outputs.jsonl').open()]
    failures=[x for x in outputs if x['subset']=='mbpp_easy' and not x['correct']]
    syntax=Counter()
    for x in failures:
        code=x.get('extracted')
        if not isinstance(code,str):syntax['no_extracted_code']+=1;continue
        try:ast.parse(code);syntax['parseable_but_failed_tests_or_runtime']+=1
        except SyntaxError:syntax['syntax_error']+=1
    diagnostics['best_mbpp']={'attempt':best['attempt_id'],'failed':len(failures),'classification':dict(syntax),
        'limitations':'Static parse of archived extracted answer only. Signature/runtime/algorithm distinctions require evaluator traces; no validation data added to training.'}
    write=lambda name,value:(ROOT/name).write_text(json.dumps(value,indent=2)+'\n')
    diagnostics['exact_checkpoint_reevaluations']=[json.loads(p.read_text()) for p in (ROOT/'reevaluations').glob('*/comparison.json')]
    write('diagnostics.json',diagnostics)
    retention=[]
    for source in ['fineweb','finemath','codeparrot']:
        p=ROOT/'analysis'/source/'report.json'
        if p.exists():
            report=json.loads(p.read_text())
            for row in report['thresholds']:
                retention.append({'source':source,'threshold':row['threshold'],'documents':row['documents'],
                  'raw_tokens':row['tokens'],'capped_tokens':row['capped_tokens'],'retention':row['capped_retention'],
                  'worst_rank_usable_proxy':row['worst_rank_usable_proxy']})
    if retention:
        with (ROOT/'retention.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(retention[0]),lineterminator='\n');writer.writeheader();writer.writerows(retention)
    # Small dependency-free SVG: curves use the measured thresholds, not a
    # document-weighted substitute or classifier-token truncation.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="370" viewBox="0 0 1050 370">',
         '<rect width="1050" height="370" fill="white"/>',
         '<text x="20" y="25" font-family="sans-serif" font-size="17">Capacity-based exposure E = p*T / capped mass (official tokenizer)</text>']
    for col,source in enumerate(['fineweb','finemath','codeparrot']):
        p=ROOT/'analysis'/source/'report.json'
        if not p.exists():continue
        data=json.loads(p.read_text());points=data['thresholds'];x0=40+col*345
        svg.append(f'<text x="{x0}" y="55" font-family="sans-serif">{source}</text>')
        maximum=max(e['nominal_lower_bound'] or 0 for row in points for e in row['exposure']) or 1
        svg.append(f'<path d="M{x0},75 V285 H{x0+280}" fill="none" stroke="black"/>')
        for i in range(len(points[0]['exposure'])):
            color=['#1565c0','#ef6c00','#388e3c','#8e24aa','#c62828'][i]
            coords=[]
            for j,row in enumerate(points):
                value=row['exposure'][i]['nominal_lower_bound'] or 0
                x=x0+j*280/max(1,len(points)-1);y=285-200*value/maximum;coords.append(f'{x:.2f},{y:.2f}')
            svg.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2"/>')
            share=points[0]['exposure'][i]['share']
            svg.append(f'<text x="{x0+(i%3)*95}" y="{325+(i//3)*18}" fill="{color}" font-family="sans-serif" font-size="11">p={share:g}</text>')
        for j,row in enumerate(points):
            threshold=row['threshold'];label='ref' if threshold is None else f'{threshold:.2f}'
            svg.append(f'<text x="{x0+j*280/max(1,len(points)-1):.2f}" y="302" font-family="sans-serif" font-size="9" text-anchor="middle">{label}</text>')
        svg.append(f'<text x="{x0}" y="70" font-family="sans-serif" font-size="10">Y: 0 to {maximum:.1f} passes; X: score threshold</text>')
    svg.append('</svg>');(ROOT/'exposure-curves.svg').write_text('\n'.join(svg))
    state=json.loads((ROOT/'screening-workflow.json').read_text()) if (ROOT/'screening-workflow.json').exists() else {}
    # Morning collection refreshes terminal evidence after the admission cutoff.
    # Never infer Slurm success merely from a saved completed results.json.
    try:
        with FileLock(str(ROOT/'screening.lock'),timeout=0):
            state=json.loads((ROOT/'screening-workflow.json').read_text())
            ids=[r['parent_job'] for r in state['cases'] if r['stage']=='parent_submitted']
            ids += [x['job'] for r in state['cases'] for x in r.get('children',[]) if x['status']=='submitted']
            jobs=Slurm({}).query(ids) if ids else {}
            for row in state['cases']:
                if row['stage']=='parent_submitted' and jobs.get(row['parent_job'],{}).get('state')=='COMPLETED':
                    if (ROOT/'executions'/row['parent_tag']/'verified.json').exists():row['stage']='children'
                for child in row.get('children',[]):
                    status=jobs.get(child.get('job'),{}).get('state')
                    if child['status']=='submitted' and status=='COMPLETED' and (ROOT/'executions'/child['tag']/'verified.json').exists():child['status']='completed'
            write_json(ROOT/'screening-workflow.json',state)
            from runs.overnight_screen import collect
            collect(state)
    except Timeout:
        pass
    comparisons=json.loads((ROOT/'screening-comparisons.json').read_text()) if (ROOT/'screening-comparisons.json').exists() else {}
    rows=[];stages={}
    initial=json.loads((ROOT/'protected/candidate.json').read_text())
    historic=json.loads(Path('/vast/alili/cs433-stage1-filtered/adaptive-round1/before-append/observations.json').read_text())['observations']
    old_uids={s['uid'] for r in historic for s in r['compute_ledger']['stages']}
    # Adaptive round-1 lineage is historical too.
    adaptive=json.loads(Path('/vast/alili/cs433-stage1-filtered/adaptive-round1/round1-observations.json').read_text())
    old_uids.update(s['uid'] for r in adaptive for s in r['compute_ledger']['stages'])
    for r in obs:
        if r['round']==2:
            for stage in r['compute_ledger']['stages']:stages[stage['uid']]=stage
    for result in (ROOT/'executions').glob('*/results.json'):
        r=json.loads(result.read_text())
        for stage in r.get('compute_ledger',{}).get('stages',[]):stages[stage['uid']]=stage
        rows.append({'attempt':result.parent.name,'status':r['status'],'scores':r.get('benchmarks'),
                     'lineage':r.get('lineage_compute'),'runtime':r.get('runtime'),
                     'pretrain_exposure':r.get('pretrain_exposure'),'sft_exposure':r.get('sft_exposure')})
        if r['status']=='completed' and r.get('benchmarks',{}).get('overall',0)>best['scores_pp']['overall']/100:
            source=Path('/vast/alili/cs433-stage1/data/chatsft_checkpoints')/result.parent.name
            protected=ROOT/'protected/new-candidates'/result.parent.name
            if source.is_dir() and not protected.exists():
                assert r['lineage_compute']['within_training_budget']
                protected.mkdir(parents=True)
                hashes={}
                for file in source.iterdir():
                    if file.is_file():
                        shutil.copyfile(file,protected/file.name)
                        assert sha256(file)==sha256(protected/file.name)
                        hashes[file.name]=sha256(file)
                (protected/'results.json').write_text(json.dumps(r,indent=2)+'\n')
                (protected/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    write('execution-summary.json',rows)
    status={'at':datetime.now().astimezone().isoformat(),'cases':dict(Counter(r['stage'] for r in state.get('cases',[]))),
            'screening_error':state.get('error'),'complete_filter_comparisons':len(comparisons.get('comparisons',[])),
            'observed_best_historical_campaign':{k:best[k] for k in ['attempt_id','p','q','scores_pp','checkpoint','lineage_compute']},
            'unique_recorded_lineage_flops':sum(s['flops'] for s in stages.values()),
            'incremental_recorded_training_flops':sum(s['flops'] for uid,s in stages.items() if uid not in old_uids),
            'compute_note':'Counts unique stage UIDs across direct screening and existing-parent extension; excludes all prior Stage1/adaptive parent/SFT UIDs from incremental total. Partial failed compute may be unknown.',
            'no_bayesian_optimization':True}
    status['data_selection_compute']={
        'fineweb_classifier_flops_already_spent':1156178986715775614,
        'codeparrot_classifier_flops_already_spent':99654113384600290,
        'new_classifier_inference_flops':0,
        'note':'Archived classifier compute is reused across thresholds; do not sum the same scoring study once per prepared variant. Native FineMath metadata requires no new classifier inference.'}
    status['surrogate']={'reference_collection_fit':str(ROOT/'reference-collection-fit'),
        'new_collection_fit':'Not run: screening uses separate dataset identities and is not yet a compatible Task B normalized snapshot. Never pool different D* as one objective.'}
    status['unfinished_backlog']=[{'id':r['id'],'stage':r['stage'],
        'remaining_children':sum(x['status'] not in ['completed','reused'] for x in r.get('children',[])),
        'reason':r.get('reason') or ('cutoff/backlog priority; not claimed executed' if r['stage'] in ['waiting_analysis','parent_ready','deferred_region'] else None)}
        for r in state.get('cases',[]) if r['stage']!='shared_reference' and (r['stage']!='children' or any(x['status'] not in ['completed','reused'] for x in r.get('children',[])))]
    write('handoff.json',status)
    lines=['# Overnight controlled filtering — live handoff','',f"Updated {status['at']}",'',
      'No posterior-mean or Thompson batches generated/submitted. The previous adaptive round is complete and preserved.',
      'Best original submission candidate and its parent/tokenizer/evaluation are copied with SHA256 checks under `protected/`.',
      '','## Status',json.dumps(status['cases']),f"Complete matched filter panels: {status['complete_filter_comparisons']}",
      f"Controller error: {status['screening_error']}",'','## Retention (official tokenizer, BOS-inclusive, cap 1025)',
      '| Source | Threshold | Documents | Raw tokens | Capped tokens | Retention |','|---|---:|---:|---:|---:|---:|']
    lines += [f"| {r['source']} | {r['threshold']} | {r['documents']} | {r['raw_tokens']} | {r['capped_tokens']} | {r['retention']:.2%} |" for r in retention]
    lines += ['','## Interpretation and limitations',
      '- Reference-layout threshold capacities are a diagnostic proxy. Exact rebuilt train/val/rank capacity is stored under `prepared/` before training.',
      '- Native FineMath score provenance is recorded; no replacement classifier or corpus expansion.',
      '- 18 common recipes and two repetitions per screening parent. Same seed 42, as required by the runner. q children are not independent parent replications.',
      '- Moderate cross-share comparisons gate D*. Multiple changed filters are not combined automatically; only one supported change can pass the conservative gate.',
      '- Random size-matched controls and independent filter-effect parent repetitions are deferred until matched panels complete; not claimed as executed.',
      '- Exact old-checkpoint reevaluation and detailed runtime/test-failure categorization remain follow-ups; static diagnostics are in diagnostics.json.',
      '- Cutoffs: D* decision 04:30, new parents 06:00, new SFT 08:00 on Dec 16 (cluster +01:00).',
      '- Campaign 3 is a predefined 35-point backlog, admitted only after the filtering gate; no arbitrary dataset winner is inferred from incomplete panels.',
      '- Final surrogate fitting for a new D* requires compatible normalized campaign observations and grouped diagnostics. Direct screening records remain separate; no incompatible pooling.',
      '', '## Follow-up commands',
      'Inspect `screening-workflow.json`, `existing-workflow.json`, `decision-status.json` and `logs/`.',
      'Regenerate this report with `python runs/overnight_handoff.py`. Do not launch Task D without new team approval.','']
    (ROOT/'HANDOFF.md').write_text('\n'.join(lines))
    print(json.dumps(status,indent=2))


if __name__=='__main__':main()
