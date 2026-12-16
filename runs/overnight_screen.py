"""Bounded one-night filtering experiment using the official preparer and runner.

No acquisition model, no recipe changes. The fixed candidate matrix and panel
are checked before submission. A new data collection requires its own records.
"""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from filelock import FileLock
from mixture_optimization.campaign import Campaign, runner_config, checkpoint_ref, require
from mixture_optimization.campaign_inputs import (prepared_manifest, verify_pretraining_spec,
    tokenizer_fingerprints, benchmark_identity, source_identity)
from mixture_optimization.campaign_slurm import Slurm
from mixture_optimization.sampling import simplex_key
from scripts.experiment_checkpoints import load_completed, sha256
from scripts.run_experiment import plan, run_experiment, write_json

ROOT=Path('/vast/alili/cs433-overnight-20261215')
BASE=Path('/vast/alili/cs433-stage1/data')
PROD=Path('/vast/alili/cs433-stage1-filtered/production')
REF={'fineweb':'fineweb_edu2_joint15','finemath':'finemath_joint64','codeparrot':'codeparrot_joint10'}
PARENT_CUTOFF=datetime.fromisoformat('2026-12-16T06:00:00+01:00')
SFT_CUTOFF=datetime.fromisoformat('2026-12-16T08:00:00+01:00')


def matrix():
    rows=[]
    cases=[('finemath',[0,1,0],['reference','90','75','50','25']),
      ('finemath',[0,.8,.2],['reference','75','50']),
      ('fineweb',[.05,.95,0],['reference','2.5','3','3.5']),
      ('fineweb',[.1,.9,0],['reference','2.5','3']),
      ('fineweb',[.2,.8,0],['reference','2.5','3']),
      ('codeparrot',[0,.9,.1],['reference','1.75','2','2.5']),
      ('codeparrot',[0,.8,.2],['reference','1.75','2'])]
    for source,p,labels in cases:
        for label in labels:
            key=source+'-'+label.replace('.','p')+'-'+'-'.join(str(round(x*100)) for x in p)
            # Progressive priority: references, moderate FM, small-share FW, CP,
            # then aggressive/high-exposure variants. Nothing silently dropped.
            priority=0 if label=='reference' else (1 if source=='finemath' and label in ['90','75'] else
              2 if source=='fineweb' and p[0]<=.1 else 3 if source=='codeparrot' else 4)
            if label in ['25','3.5']:priority=5
            rows.append({'id':key,'source':source,'label':label,'p':p,'priority':priority,'stage':'waiting_analysis'})
    assert len(rows)==25
    return rows


def setup_case(row,c,panel):
    aliases=REF.copy();recipe=copy.deepcopy(c.manifest['recipe'])
    if row.get('phase')=='mixture':
        frozen_collection=json.loads((ROOT/'dataset-freeze.json').read_text())
        aliases=frozen_collection['aliases'].copy()
        for source,alias in aliases.items():
            if alias!=REF[source]:
                data=json.loads((ROOT/'prepared'/f'{alias}.json').read_text())
                recipe['reference_data_builds']['pretraining'][source]=data['spec']
    if row['label']!='reference':
        alias=f"overnight_{row['source']}_{row['label'].replace('.','p')}"
        path=ROOT/'prepared'/f'{alias}.json'
        if not path.exists():return False
        data=json.loads(path.read_text());aliases[row['source']]=alias
        recipe['reference_data_builds']['pretraining'][row['source']]=data['spec']
    recipe['pretraining_aliases']=aliases
    # Keep domain-loss evaluation sources fixed to the historical reference
    # corpora, independently of training treatment, for interpretable comparisons.
    settings=copy.deepcopy(c.settings);settings['pretraining_aliases']=aliases
    identities={};file_stamps={}
    benchmark=benchmark_identity(recipe)
    for source,alias in aliases.items():
        _,m,files,_=prepared_manifest(BASE,alias,'pretrain')
        verify_pretraining_spec(m,source,alias,recipe,benchmark)
        identities[source]=m['fingerprint'];file_stamps.update(files)
    capacity=json.loads((PROD/'capacity.json').read_text())['sources'].copy()
    for source,alias in aliases.items():
        if alias!=REF[source]:capacity.update(json.loads((ROOT/'prepared'/f'{alias}.json').read_text())['capacity']['sources'])
    exposure=[]
    for source,share in zip(['fineweb','finemath','codeparrot'],row['p']):
        v=capacity[aliases[source]]
        exposure.append({'source':source,'share':share,'capped_tokens':v['capped_tokens'],
           'nominal_lower_bound':share*3798990848/v['capped_tokens'] if share else 0,
           'worst_rank_lower_bound':share*3798990848/(8*min(v['rank_capped_tokens'])) if share else 0})
    row.update(aliases=aliases,recipe=recipe,settings=settings,dataset_fingerprints=identities,
               files=file_stamps,source_identity=source_identity(),tokenizer=tokenizer_fingerprints(BASE),exposure=exposure)
    parent=None
    if row['label']=='reference' and aliases==REF and not row.get('force_new_parent'):
        for item in c.parents.values():
            if item['p']==row['p'] and item['repeat_of'] is None:
                parent=c.accepted_parent(item['parent_id'],BASE)
                if parent:
                    row['original_parent_id']=item['parent_id'];break
    if parent:
        row['parent_tag']=parent['attempt_id'];row['stage']='children';row['parent_reused']=True
    else:
        row['parent_tag']='overnight-'+row['id']+'-parent';row['stage']='parent_ready';row['parent_reused']=False
    if not parent and row.get('phase')=='mixture':
        state_path=ROOT/'screening-workflow.json'
        previous=json.loads(state_path.read_text())['cases'] if state_path.exists() else []
        for case in previous:
            if case.get('phase')=='mixture' or case.get('aliases')!=aliases or case['p']!=row['p'] or case['stage']!='children':continue
            if case['dataset_fingerprints']!=identities:continue
            load_completed(BASE,checkpoint_ref(case['parent_tag'],'base',7246),row['tokenizer'],8)
            row.update(parent_tag=case['parent_tag'],parent_reused=True,stage='children',screen_parent_reused=case['id'])
            break
    row['children']=[]
    observations=json.loads((PROD/'observations.json').read_text())['observations']
    qrows=row.get('q_plan') or (panel['recipes']+[next(r for r in panel['recipes'] if r['q_id']==qid) for qid in panel['repetitions']])
    for i,item in enumerate(qrows):
        child={'tag':f"overnight-{row['id']}-q{i:02}",'q':item['q'],'q_id':item['q_id'],'slot':i,'status':'ready'}
        # Reuse only validated observations on the exact accepted physical parent.
        if parent and i<(38 if row.get('phase')=='mixture' else 18):
            found=next((r for r in observations if r['parent_attempt_id']==parent['attempt_id'] and simplex_key(r['q'])==simplex_key(item['q'])),None)
            if found:child.update(status='reused',observation=found)
            else:
                pending=next((r for r in c.children.values() if r['parent_id']==row['original_parent_id'] and r['q_id']==item['q_id'] and r['repetition_index']==1),None)
                if pending:child.update(status='external_pending',external_id=pending['experiment_id'])
        if row.get('screen_parent_reused') and i<38:
            prior=next(r for r in previous if r['id']==row['screen_parent_reused'])
            match=next((x for x in prior['children'] if x['q_id']==item['q_id'] and x['status'] in ['completed','reused']),None)
            if match:
                if match['status']=='reused':child.update(status='reused',observation=match['observation'])
                else:
                    result=json.loads((ROOT/'executions'/match['tag']/'results.json').read_text())
                    child.update(status='reused',observation={'scores_pp':{k:100*v for k,v in result['benchmarks'].items()},'source_attempt':match['tag']})
        row['children'].append(child)
    (ROOT/'cases'/row['id']).mkdir(parents=True,exist_ok=True)
    write_json(ROOT/'cases'/row['id']/'frozen.json',row)
    return True


def submit_runner(row,child=None):
    phase='sft' if child else 'pretrain';tag=child['tag'] if child else row['parent_tag']
    directory=ROOT/'executions'/tag;directory.mkdir(parents=True,exist_ok=True)
    config=runner_config(row['recipe'],row['settings'],{'q':child['q']} if child else {'p':row['p']},phase,tag,
                         parent_attempt=row['parent_tag'] if child else None)
    config['evaluation']['loss_sources']=REF.copy()
    checkpoint=load_completed(BASE,config['checkpoint'],row['tokenizer'],8) if child else None
    resolved=plan(copy.deepcopy(config),checkpoint)
    assert resolved['planned_compute']['total_flops']<=3e18
    write_json(directory/'config.json',config)
    write_json(directory/'frozen.json',{k:row[k] for k in ['source_identity','files','tokenizer','dataset_fingerprints','aliases']})
    # sbatch copies the script into its spool. Do not keep an NFS shell file
    # open throughout training: replacing it caused post-training ESTALE.
    command=['runs/overnight_worker.sh',str(directory)]
    job=subprocess.check_output(['sbatch','--parsable','--partition=champollion','--nodes=1','--ntasks=1','--exclusive',
        '--gres=gpu:nvidia_a100-sxm4-80gb:8','--cpus-per-task=64','--mem=512G',
        '--time=04:00:00' if child is None else '--time=01:00:00',f'--chdir={Path.cwd()}',
        f'--job-name=overnight-{phase}-{tag[-40:]}',f'--output={directory}/slurm-%j.out',*command],text=True).strip().split(';')[0]
    assert job.isdecimal()
    print('SUBMITTED',job,tag,flush=True)
    if child:child.update(job=job,status='submitted')
    else:row.update(parent_job=job,stage='parent_submitted')


def worker(directory):
    frozen=json.loads((directory/'frozen.json').read_text());config=json.loads((directory/'config.json').read_text())
    assert source_identity()==frozen['source_identity'] and tokenizer_fingerprints(BASE)==frozen['tokenizer']
    for rel,expected in frozen['files'].items():
        s=(BASE/rel).stat();assert [s.st_size,s.st_mtime_ns]==expected,rel
    import torch
    assert torch.cuda.device_count()==8
    # Official runner enforces exact parent checkpoint/optimizer and 3e18 budget.
    run_experiment(directory/'config.json',BASE)
    r=json.loads((directory/'results.json').read_text());assert r['status']=='completed'
    if config['mode']=='sft':
        assert sum(1 for line in (directory/'outputs.jsonl').open() if line.strip())==638
        assert r['lineage_compute']['within_training_budget']
    write_json(directory/'verified.json',{'status':'verified','job':os.environ['SLURM_JOB_ID'],'config_sha256':sha256(directory/'config.json')})


def collect(state):
    completed=[]
    for row in state['cases']:
        if row.get('phase')=='mixture':continue
        if row.get('reference_of'):
            original=next(r for r in state['cases'] if r['id']==row['reference_of'])
            row={**original,'id':row['id'],'source':row['source']}
        values=[]
        for child in row.get('children',[]):
            if child['status']=='reused':scores=child['observation']['scores_pp']
            elif child['status']=='completed':
                r=json.loads((ROOT/'executions'/child['tag']/'results.json').read_text());scores={k:100*v for k,v in r['benchmarks'].items()}
            else:continue
            values.append({'slot':child['slot'],'q_id':child['q_id'],'scores_pp':scores,'tag':child['tag'],'status':child['status']})
        if len(values)>=18 and all(any(v['slot']==i for v in values) for i in range(18)):
            completed.append({**{k:row[k] for k in ['id','source','label','p','dataset_fingerprints','exposure']},'values':values})
    comparisons=[]
    for case in completed:
        if case['label']=='reference':continue
        target=case['id'].replace('25-confirm','reference-confirm') if '-confirm-' in case['id'] else None
        ref=next((r for r in completed if r['source']==case['source'] and r['label']=='reference' and r['p']==case['p']
                  and (r['id']==target if target else '-confirm-' not in r['id'])),None)
        if not ref:continue
        a={r['slot']:r for r in case['values']};b={r['slot']:r for r in ref['values']}
        import statistics
        differences={benchmark:[a[i]['scores_pp'][benchmark]-b[i]['scores_pp'][benchmark] for i in range(18)] for benchmark in a[0]['scores_pp']}
        comparisons.append({'case':case['id'],'reference':ref['id'],'paired_n':18,
            'differences':differences,'mean':{k:statistics.mean(v) for k,v in differences.items()},
            'median':{k:statistics.median(v) for k,v in differences.items()},
            'wins':sum(x>0 for x in differences['overall']),'losses':sum(x<0 for x in differences['overall']),
            'limitations':'One physical parent per treatment; q pairs are not independent parent replications.'})
    write_json(ROOT/'screening-comparisons.json',{'complete_panels':completed,'comparisons':comparisons,
        'dataset_freeze':'not_selected_pending_cross-share_and_confirmation_review','no_bayesian_optimization':True})


def controller():
    start=time.monotonic();state_path=ROOT/'screening-workflow.json'
    with FileLock(str(ROOT/'screening.lock'),timeout=0):
        state=json.loads(state_path.read_text()) if state_path.exists() else {'cases':matrix(),'preparations':{},'jobs':[]}
        state['jobs'].append(os.environ['SLURM_JOB_ID']);c=Campaign(PROD);panel=json.loads((ROOT/'panel.json').read_text())
        state['cutoffs']={'parents':PARENT_CUTOFF.isoformat(),'sft':SFT_CUTOFF.isoformat()}
        write_json(state_path,state)
        try:
            while True:
                now=datetime.now().astimezone()
                c=Campaign(PROD)
                external_observations=None
                if (ROOT/'campaign3-design.json').exists() and not state.get('campaign3_registered'):
                    design=json.loads((ROOT/'campaign3-design.json').read_text())
                    assert design['status']=='frozen' and (ROOT/'dataset-freeze.json').exists()
                    state['cases'].extend(design['cases']);state['campaign3_registered']=True
                    write_json(state_path,state)
                jobids=[r['parent_job'] for r in state['cases'] if r.get('stage')=='parent_submitted']
                jobids += [child['job'] for r in state['cases'] for child in r.get('children',[]) if child['status']=='submitted']
                jobids += [r['job'] for r in state['preparations'].values() if r['state']=='submitted']
                known=Slurm(c.settings['slurm']).query(jobids) if jobids else {}
                for prep in state['preparations'].values():
                    if prep['state']=='submitted' and prep['job'] in known and known[prep['job']]['state'] in ['COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY']:
                        prep['state']=known[prep['job']]['state']
                for row in sorted(state['cases'],key=lambda x:x['priority']):
                    if row.get('phase')=='mixture' and row['stage']=='waiting_analysis' and row['tranche']!='A':
                        previous_tranches={'B':{'A'},'C':{'A','B'}}[row['tranche']]
                        earlier=[r for r in state['cases'] if r.get('phase')=='mixture' and r['tranche'] in previous_tranches and r['stage']!='deferred_region']
                        if not all(r.get('stage')=='children' and all(ch['status'] in ['completed','reused'] for ch in r.get('children',[])[:20]) for r in earlier):continue
                    if row['stage']=='waiting_analysis':
                        if row['label']=='reference' and row.get('phase')!='mixture' and not row.get('force_new_parent'):
                            original=next((r for r in state['cases'] if r['id']!=row['id'] and r['label']=='reference' and r['p']==row['p'] and r['stage'] not in ['waiting_analysis','shared_reference']),None)
                            if original:
                                row.update(stage='shared_reference',reference_of=original['id']);continue
                        if row['label']!='reference' and row.get('phase')!='mixture':
                            key=row['source']+'-'+row['label'];report=ROOT/'analysis'/row['source']/'report.json'
                            if not report.exists():continue
                            if key not in state['preparations'] and now<PARENT_CUTOFF and sum(p['state']=='submitted' for p in state['preparations'].values())<3:
                                job=subprocess.check_output(['sbatch','--parsable',f'--chdir={Path.cwd()}',f'--job-name=overnight-prep-{key}',
                                  f'--output={ROOT}/logs/prepare-%j.log','runs/slurm_overnight_prepare.sh',row['source'],row['label']],text=True).strip()
                                state['preparations'][key]={'job':job,'state':'submitted'};write_json(state_path,state)
                            if state['preparations'].get(key,{}).get('state') in ['FAILED','TIMEOUT','OUT_OF_MEMORY']:
                                row.update(stage='blocked_preparation',reason='See preparation job log');continue
                        setup_case(row,c,panel)
                    if row['stage']=='parent_submitted':
                        status_=known.get(row['parent_job'],{}).get('state')
                        if status_=='COMPLETED':
                            load_completed(BASE,checkpoint_ref(row['parent_tag'],'base',7246),row['tokenizer'],8)
                            assert (ROOT/'executions'/row['parent_tag']/'verified.json').exists()
                            row['stage']='children'
                        elif status_ in ['FAILED','TIMEOUT','OUT_OF_MEMORY']:row.update(stage='failed_parent',reason=status_)
                    for child in row.get('children',[]):
                        if child['status']=='external_pending':
                            attempt=c.latest().get(child['external_id'])
                            if attempt and attempt['slurm_state']=='COMPLETED':
                                from mixture_optimization.campaign_results import observations
                                if external_observations is None:
                                    external_observations={v['logical_experiment_id']:v for v in observations(c)['observations']}
                                found=external_observations.get(child['external_id'])
                                if found:child.update(status='reused',observation=found)
                        if child['status']=='submitted':
                            status_=known.get(child['job'],{}).get('state')
                            if status_=='COMPLETED':
                                assert (ROOT/'executions'/child['tag']/'verified.json').exists();child['status']='completed'
                            elif status_ in ['FAILED','TIMEOUT','OUT_OF_MEMORY']:child['status']='failed';child['reason']=status_
                active=subprocess.check_output(['squeue','-h','-u',str(os.getuid()),'-p','champollion','-o','%i'],text=True).split()
                own=sum(r['stage']=='parent_submitted' for r in state['cases'])+sum(ch['status']=='submitted' for r in state['cases'] for ch in r.get('children',[]))
                slots=max(0,min(7-own,15-len(active)))
                # Once the existing-parent extension is done, reclaim its slots
                # for the controlled critical path, still respecting total 15.
                existing_path=ROOT/'existing-workflow.json'
                if existing_path.exists() and json.loads(existing_path.read_text()).get('stage')=='finished':
                    # Keep one slot for the queued exact-checkpoint diagnostic.
                    slots=max(0,min(14-own,15-len(active)))
                # Reserve one of the screening slots for a moderate FineMath
                # parent as soon as its analysis/preparation is ready.
                fm_ready=next((r for r in state['cases'] if r['source']=='finemath' and r['label'] in ['90','75'] and r['stage']=='parent_ready'),None)
                if slots and fm_ready and now<PARENT_CUTOFF:
                    submit_runner(fm_ready);slots-=1;write_json(state_path,state)
                # In priority waves, launch matched-panel children round-robin
                # rather than consuming all slots on one parent at a time.
                ready_children=[r for r in state['cases'] if r['stage']=='children']
                for slot in range(20):
                    for row in sorted(ready_children,key=lambda x:x['priority']):
                        if slots and now<SFT_CUTOFF and slot<len(row['children']) and row['children'][slot]['status']=='ready':
                            submit_runner(row,row['children'][slot]);slots-=1;write_json(state_path,state)
                # Common comparisons before additional global/local slots. Keep
                # global coverage ahead of local work when time is short.
                for row in sorted(state['cases'],key=lambda x:x['priority']):
                    if row['stage']=='children' and now<SFT_CUTOFF:
                        limit=len(row['children'])
                        if row.get('phase')=='mixture':
                            peers=[r for r in state['cases'] if r.get('phase')=='mixture' and r['tranche']==row['tranche'] and r['stage']!='deferred_region']
                            if not all(r.get('stage')=='children' and all(ch['status'] in ['completed','reused'] for ch in r.get('children',[])[:20]) for r in peers):limit=20
                        for child in row['children'][:limit]:
                            if slots and child['status']=='ready':submit_runner(row,child);slots-=1;write_json(state_path,state)
                    if slots and row['stage']=='parent_ready' and now<PARENT_CUTOFF:
                        submit_runner(row);slots-=1;write_json(state_path,state)
                collect(state);write_json(state_path,state)
                if int((time.monotonic()-start)//60)%10==0:
                    subprocess.run([sys.executable,'runs/overnight_handoff.py'],check=True)
                if now>=SFT_CUTOFF:
                    state['status']='cutoff_no_new_admissions';write_json(state_path,state);return
                if all(r['stage'] in ['shared_reference','blocked_preparation','failed_parent','deferred_region'] or
                       (r['stage']=='children' and all(ch['status'] in ['completed','reused','failed'] for ch in r['children']))
                       for r in state['cases']):
                    state['status']='current_backlog_complete';write_json(state_path,state)
                    # The gate may still create a fixed collection/grid. Stay
                    # alive until decision cutoff, without inventing more work.
                if (ROOT/'screening-handoff.request').exists():
                    (ROOT/'screening-handoff.request').unlink()
                    state['status']='operational_handoff';write_json(state_path,state);return
                if time.monotonic()-start>10500:
                    state['successor']=subprocess.check_output(['sbatch','--parsable',f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                      f'--chdir={Path.cwd()}','--job-name=overnight_screen_controller',f'--output={ROOT}/logs/screen-%j.log',
                      'runs/slurm_overnight_screen.sh'],text=True).strip();write_json(state_path,state);return
                time.sleep(60)
        except BaseException as e:
            state['error']=repr(e);write_json(state_path,state);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=Path);a=parser.parse_args()
    worker(a.worker) if a.worker else controller()
