"""December 16 fixed-filter, global-SFT and learning-curve execution plan.

Site-specific orchestration around the existing official runner, validators,
sampling utilities and Slurm accounting. No surrogate acquisition.
"""
import argparse
from collections import Counter
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np
from filelock import FileLock
from mixture_optimization.campaign import Campaign, checkpoint_ref, runner_config
from mixture_optimization.campaign_inputs import (prepared_manifest, verify_pretraining_spec,
    tokenizer_fingerprints, benchmark_identity, source_identity)
from mixture_optimization.campaign_slurm import Slurm
from mixture_optimization.design import digest, Q_SOURCES
from mixture_optimization.sampling import candidate_pool, Maximin, simplex_key
from scripts.experiment_checkpoints import load_completed, read_checkpoint, require_optimizer, sha256
from scripts.run_experiment import plan, run_experiment, write_json

ROOT=Path('/vast/alili/cs433-final-20261216')
BASE=Path('/vast/alili/cs433-stage1/data')
HISTORY=Path('/vast/alili/cs433-stage1-filtered/production')
OVERNIGHT=Path('/vast/alili/cs433-overnight-20261215')
ALIASES={'fineweb':'fineweb_edu2_joint15','finemath':'overnight_finemath_25','codeparrot':'codeparrot_joint10'}
REFERENCE={'fineweb':'fineweb_edu2_joint15','finemath':'finemath_joint64','codeparrot':'codeparrot_joint10'}
DETAIL=[10,20,35,50,75,100,125]
PARENT_CUTOFF=datetime.fromisoformat('2026-12-16T18:00:00+01:00')
SFT_CUTOFF=datetime.fromisoformat('2026-12-16T21:00:00+01:00')
EVAL_CUTOFF=datetime.fromisoformat('2026-12-16T22:30:00+01:00')


def recipe_id(q):return 'q-'+digest(simplex_key(q))[:20]


def mbpp_sweep(q):
    r=np.asarray(q,dtype=float).copy();r[3]=0;r/=r.sum()
    values=[]
    for m in [0,.05,.10,.20,.30,.40,.50,.60,.6631,.70,.80,.90,1]:
        v=(1-m)*r;v[3]=m;values.append({'q':v.tolist(),'category':'mbpp_sweep','mbpp':m})
    return values


def build_recipes(observations, sampling, seed):
    ranked=sorted(observations,key=lambda x:x['scores_pp']['overall'],reverse=True)
    q03=next(x['q'] for x in observations if x['q_id']=='q-4a8396369515e7c474c6')
    math_anchor=[.025,.35,.4,.005,.07,.15];balanced=[1/6]*6
    strong=[q03,math_anchor,balanced]
    for row in ranked:
        if simplex_key(row['q']) not in {simplex_key(q) for q in strong}:strong.append(row['q'])
        if len(strong)==8:break
    shared=[{'q':q,'category':'strong'} for q in strong]+mbpp_sweep(q03)
    rng=np.random.default_rng(seed)
    candidates,_=candidate_pool(Q_SOURCES,[r['q'] for r in shared],sampling,rng)
    selector=Maximin(candidates)
    for i in range(len(shared)):selector.add(i)
    allowed=candidates[:,5]<.95 # avoid the already consistently poor pure SmolTalk vertex
    while len(shared)<40:shared.append({'q':candidates[selector.choose(allowed)].tolist(),'category':'global_shared'})
    assert len({simplex_key(r['q']) for r in shared})==40
    return shared,q03,selector,allowed


def parent_recipes(shared,q03,selector,allowed,index):
    rows=copy.deepcopy(shared);seen={simplex_key(r['q']) for r in rows}
    # Parent-specific feasible transfers around four distinct historical anchors.
    local=[]
    for delta in [.005,.01,.025,.05,.10]:
        for anchor in [shared[i]['q'] for i in [0,1,3,4]]:
            for i in range(6):
                j=(i+1+index%5)%6
                if i==j or anchor[j]<delta:continue
                q=list(anchor);q[i]+=delta;q[j]-=delta
                if simplex_key(q) in seen:continue
                seen.add(simplex_key(q));local.append({'q':q,'category':'local','delta':delta})
                if len(local)==8:break
            if len(local)==8:break
        if len(local)==8:break
    assert len(local)==8;rows+=local
    for i in range(8):
        a=np.asarray(shared[(i+index)%8]['q']);b=np.asarray(shared[(i+index+3)%8]['q'])
        for lam in [.25,.5,.75,.125,.875]:
            q=(lam*a+(1-lam)*b).tolist()
            if simplex_key(q) not in seen:
                seen.add(simplex_key(q));rows.append({'q':q,'category':'interpolation','lambda':lam});break
        else:raise ValueError('Interpolation duplicate exhaustion')
    for _ in range(17):
        while True:
            q=selector.candidates[selector.choose(allowed)].tolist()
            if simplex_key(q) not in seen:break
        seen.add(simplex_key(q));rows.append({'q':q,'category':'global_extra'})
    for destination in [1,2,4,5]:
        q=list(q03);q[destination]+=q[3];q[3]=0
        if simplex_key(q) in seen:
            q=list(q03);mass=q[3]/2;q[destination]+=mass;q[3]-=mass
        assert simplex_key(q) not in seen
        seen.add(simplex_key(q));rows.append({'q':q,'category':'mbpp_replacement','destination':Q_SOURCES[destination]})
    assert len(rows)==77 and len(seen)==77
    rows += [{**copy.deepcopy(rows[i]),'category':'repeat','repeat_slot':i} for i in [0,1,3,4]]
    assert len(rows)==81
    for row in rows:row['q_id']=recipe_id(row['q'])
    return rows


def parent_info(tag):
    ck=load_completed(BASE,checkpoint_ref(tag,'base',7246),tokenizer_fingerprints(BASE),8)
    assert ck.ledger['stages'][-1]['tokens']==3798990848 and ck.ledger['train_flops']<3e18
    assert ck.meta['user_config']['scheduling_mode']=='capped_crop_compensated'
    cache=BASE/'experiment_runner/domain_losses'/f"{ck.ledger['stages'][-1]['uid']}.json"
    saved=json.loads(cache.read_text())
    assert saved['checkpoint']==ck.spec and saved['metadata_sha256']==ck.metadata_sha256
    # Cache stores fingerprints keyed by alias. Preserve that exact mapping;
    # earlier recovery used a differently keyed domain map and failed.
    for alias,fingerprint in saved['settings']['source_fingerprints'].items():
        _,manifest,_,_=prepared_manifest(BASE,alias,'pretrain');assert manifest['fingerprint']==fingerprint
    return {'tag':tag,'checkpoint_metadata_sha256':ck.metadata_sha256,'optimizer_ranks':ck.optimizer_ranks,
       'ledger':ck.ledger,'domain_settings':saved['settings'],'domain_cache_sha256':sha256(cache)}


def setup():
    assert not (ROOT/'design.json').exists(),'Do not regenerate an admitted design'
    c=Campaign(HISTORY);obs=json.loads((HISTORY/'observations.json').read_text())['observations']
    old_state=json.loads((OVERNIGHT/'screening-workflow.json').read_text())
    panel=json.loads((OVERNIGHT/'panel.json').read_text())
    q03=next(x['q'] for x in panel['recipes'] if x['q_id']=='q-4a8396369515e7c474c6')
    for case in old_state['cases']:
        for child in case.get('children',[]):
            if child['status']=='completed':
                result=json.loads((OVERNIGHT/'executions'/child['tag']/'results.json').read_text())
                obs.append({'q':child['q'],'q_id':child['q_id'],'parent_attempt_id':case['parent_tag'],
                            'scores_pp':{k:100*v for k,v in result['benchmarks'].items()},'attempt_id':child['tag']})
    shared,q03,selector,allowed=build_recipes(obs,c.manifest['config']['sampling'],43320261216)
    selected_cases=['finemath-75-0-80-20','finemath-25-0-80-20','finemath-25-0-60-40','finemath-25-0-100-0']
    parents=[]
    for case_id in selected_cases:
        row=next(r for r in old_state['cases'] if r['id']==case_id)
        parents.append({'id':case_id,'p':row['p'],'tag':row['parent_tag'],'kind':'existing','aliases':row['aliases']})
    ref=next(r for r in c.parents.values() if r['p']==[.05,.95,0] and r['repeat_of'] is None)
    accepted=c.accepted_parent(ref['parent_id'],BASE);assert accepted
    parents.append({'id':'reference-5-95-0','p':[.05,.95,0],'tag':accepted['attempt_id'],'kind':'existing','aliases':REFERENCE})
    for p in [[0,.9,.1],[0,.85,.15],[0,.75,.25],[0,.7,.3],[.05,.95,0],[.05,.75,.2]]:
        name='fm25-'+'-'.join(str(round(v*100)) for v in p)
        assert not any(r.get('aliases')==ALIASES and r['p']==p and r.get('parent_tag') for r in old_state['cases']),name
        parents.append({'id':name,'p':p,'tag':'final-'+name+'-parent','kind':'new','aliases':ALIASES})
    recipe=copy.deepcopy(c.manifest['recipe']);recipe['pretraining_aliases']=ALIASES
    fm=json.loads((OVERNIGHT/'prepared/overnight_finemath_25.json').read_text())
    recipe['reference_data_builds']['pretraining']['finemath']=fm['spec']
    settings=copy.deepcopy(c.settings);settings['pretraining_aliases']=ALIASES
    files={};datasets={};benchmark=benchmark_identity(recipe)
    for name,alias in ALIASES.items():
        _,manifest,stamps,_=prepared_manifest(BASE,alias,'pretrain')
        verify_pretraining_spec(manifest,name,alias,recipe,benchmark)
        datasets[name]={'alias':alias,'fingerprint':manifest['fingerprint'],'spec':manifest['spec']};files.update(stamps)
    tasks=[];reused=[]
    for index,parent in enumerate(parents):
        parent['status']='ready' if parent['kind']=='new' else 'completed'
        if parent['kind']=='existing':parent['verified_identity']=parent_info(parent['tag'])
        for slot,row in enumerate(parent_recipes(shared,q03,selector,allowed,index)):
            detailed=index<2 and (row['q_id']==recipe_id(q03) or row['q_id'] in [recipe_id(shared[1]['q']),recipe_id(shared[2]['q'])]
                or index<2 and row['category']=='mbpp_sweep' and row.get('mbpp') in [0,.2,.4,1])
            steps=DETAIL if detailed else ([50,100] if slot<40 else [])
            old=next((r for r in obs if r['parent_attempt_id']==parent['tag'] and simplex_key(r['q'])==simplex_key(row['q'])),None)
            if old and row['category']!='repeat' and not steps:
                reused.append({'parent':parent['id'],'slot':slot,'attempt':old['attempt_id'],'q_id':row['q_id']});continue
            tasks.append({**row,'parent':parent['id'],'slot':slot,'tag':f'final-{parent["id"]}-s{slot:02}',
                'steps':steps,'detailed':detailed,'status':'ready','prior_final':old['attempt_id'] if old else None,
                'reason_if_repeated':'Intermediate learning curve on same 148-step schedule' if old and steps else None})
    best=OVERNIGHT/'protected/new-candidates/overnight-finemath-75-0-80-20-q03'
    assert (best/'model_000148.pt').is_file()
    protected=ROOT/'protected/initial-best';shutil.copytree(best,protected)
    assert sha256(protected/'model_000148.pt')==sha256(best/'model_000148.pt')
    for source in (OVERNIGHT/'protected').glob('*.json'):shutil.copyfile(source,ROOT/'protected'/source.name)
    design={'parents':parents,'tasks':tasks,'reused':reused,'shared_panel':shared,'q03':q03,
      'seed':43320261216,'training_seed':42,'recipe':recipe,'settings':settings,'datasets':datasets,
      'files':files,'tokenizer':tokenizer_fingerprints(BASE),'source':source_identity(),'benchmark':benchmark,
      'protected_best_sha256':sha256(protected/'model_000148.pt'),
      'cutoffs':{'parent':PARENT_CUTOFF.isoformat(),'sft':SFT_CUTOFF.isoformat(),'eval':EVAL_CUTOFF.isoformat()},
      'count_note':'81 targeted executions per parent: all 13 requested MBPP levels plus the exact historical q03 (strong slot), 36 global, 4 repeats. No pure SmolTalk.',
      'no_bayesian_acquisition':True}
    write_json(ROOT/'design.json',design)
    write_json(ROOT/'state.json',{'parents':parents,'tasks':tasks,'controllers':[],'baseline':[
      {'parent':p['id'],'tag':p['tag'],'status':'ready'} for p in parents[:2]],'status':'ready'})
    print('DESIGN',len(parents),'parents',len(tasks),'SFT ready',len(reused),'reused',flush=True)


def config_for(design,parent,task=None):
    phase='sft' if task else 'pretrain';tag=task['tag'] if task else parent['tag']
    settings=copy.deepcopy(design['settings']);settings['pretraining_aliases']=parent['aliases']
    config=runner_config(design['recipe'],settings,{'q':task['q']} if task else {'p':parent['p']},phase,tag,
                         parent_attempt=parent['tag'] if task else None)
    config['evaluation']['loss_sources']=REFERENCE.copy()
    if task:
        identity=parent_info(parent['tag']);saved=identity['domain_settings']
        config['evaluation'].update(loss_sources=saved['sources'],loss_tokens_per_source=saved['requested_tokens'],
          loss_device_batch_size=saved['device_batch_size'],loss_num_gpus=saved['num_gpus'])
        config['sft']['save_steps']=task['steps']
        ck=load_completed(BASE,config['checkpoint'],design['tokenizer'],8)
    else:ck=None
    result=plan(copy.deepcopy(config),ck);assert result['planned_compute']['total_flops']<=3e18
    return config


def validate_environment(design):
    assert source_identity()==design['source'],'Deployed code changed after design freeze'
    assert tokenizer_fingerprints(BASE)==design['tokenizer']
    assert benchmark_identity(design['recipe'])==design['benchmark']
    for rel,expected in design['files'].items():
        s=(BASE/rel).stat();assert [s.st_size,s.st_mtime_ns]==expected,rel


def evaluate(spec,output,data_flops=0):
    output.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=env.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    command=[sys.executable,'-m','scripts.evaluate','--model',spec,'--suite','data/val','--batch-size','256',
      '--data-flops',str(data_flops),'--output',str(output/'evaluation.json'),'--save-outputs',str(output/'outputs.jsonl')]
    subprocess.run(command,env=env,check=True)
    result=json.loads((output/'evaluation.json').read_text());assert result['budget']['within_budget']
    assert result['summary']['num_problems']==638
    assert sum(bool(l.strip()) for l in (output/'outputs.jsonl').open())==638
    return result


def worker(directory):
    design=json.loads((ROOT/'design.json').read_text());validate_environment(design)
    task=json.loads((directory/'task.json').read_text());config=json.loads((directory/'config.json').read_text()) if (directory/'config.json').exists() else None
    if task.get('baseline'):
        parent=next(p for p in design['parents'] if p['id']==task['parent']);parent_info(parent['tag'])
        result=evaluate('base:'+parent['tag']+':7246',directory)
        write_json(directory/'verified.json',{'status':'completed','baseline':True,'job':os.environ['SLURM_JOB_ID']});return
    import torch
    assert torch.cuda.device_count()==8
    run_experiment(directory/'config.json',BASE)
    result=json.loads((directory/'results.json').read_text());assert result['status']=='completed'
    if config['mode']=='pretrain':
        parent_info(config['experiment_id'])
    else:
        tag=config['output_tag'];curves=[]
        for step in task['steps']:
            if datetime.now().astimezone()>=EVAL_CUTOFF:break
            ck=read_checkpoint(BASE,'sft',tag,step);require_optimizer(ck,8)
            assert ck.ledger['train_flops']<=3e18
            for filename in ck.files:
                if filename.endswith('.pt'):
                    with ZipFile(ck.directory/filename) as archive:assert archive.namelist()
            # Training is finished. Snapshot evaluation is read-only, in a separate process.
            scores=evaluate(ck.spec,directory/f'eval-{step:03}')
            ck.verify_unchanged()
            write_json(directory/f'eval-{step:03}'/'metadata.json',ck.meta)
            marker={'experiment_id':tag,'spec':ck.spec,'num_gpus':8,'files':ck.files,
                'metadata_sha256':ck.metadata_sha256,'tokenizer_fingerprints':design['tokenizer'],
                'parent':result.get('parent')}
            write_json(ck.marker,marker)
            curves.append({'step':step,'score':scores['summary']['final_score'],'budget':scores['budget'],
                'metadata_sha256':ck.metadata_sha256})
        write_json(directory/'learning-curve.json',{'horizon':148,'schedule_note':'Intermediate points from one 148-step LR schedule; not independent shorter runs.',
            'points':curves,'final_score':result['benchmarks']['overall']})
        # Retain the final and best intermediate payload per run; all evaluated
        # metadata, outputs and cost ledgers survive. No unrelated tag is touched.
        best=max(curves,key=lambda r:r['score'])['step'] if curves else None
        payload=BASE/'chatsft_checkpoints'/tag
        for step in task['steps']:
            if step==best or not (directory/f'eval-{step:03}'/'metadata.json').exists():continue
            for file in payload.glob(f'*_{step:06d}*.pt'):file.unlink()
            marker=payload/f'runner_{step:06d}.json'
            if marker.exists():marker.unlink()
        write_json(directory/'payload-retention.json',{'final_step':148,'retained_intermediate':best,'policy':'per-run best intermediate + final pending global review'})
    write_json(directory/'verified.json',{'status':'completed','job':os.environ['SLURM_JOB_ID'],'config_sha256':sha256(directory/'config.json')})


def submit(design,parent,task=None,baseline=None):
    tag=task['tag'] if task else ('baseline-'+parent['id'] if baseline else parent['tag'])
    directory=ROOT/'executions'/tag;directory.mkdir(parents=True,exist_ok=True)
    item=task or ({'baseline':True,'parent':parent['id']} if baseline else {'parent':parent['id']})
    if not baseline:write_json(directory/'config.json',config_for(design,parent,task))
    write_json(directory/'task.json',item)
    args=['sbatch','--parsable','--partition=champollion','--nodes=1','--ntasks=1','--exclusive',
      '--gres=gpu:nvidia_a100-sxm4-80gb:8','--cpus-per-task=64','--mem=512G',
      '--time=02:00:00' if task is None and not baseline else '--time=01:00:00',
      f'--chdir={Path.cwd()}',f'--job-name=final-{tag[-50:]}',f'--output={directory}/slurm-%j.out',
      'runs/slurm_final_worker.sh',str(directory)]
    # Persist a named reservation first. Ambiguous sbatch failures stop the
    # controller and are never blindly resubmitted.
    write_json(directory/'submission.json',{'status':'submitting','argv':args})
    job=subprocess.check_output(args,text=True).strip().split(';')[0];assert job.isdecimal()
    record=baseline if baseline is not None else task if task is not None else parent
    record.update(job=job,status='submitted',directory=str(directory))
    write_json(directory/'submission.json',{'status':'submitted','job':job,'argv':args})
    print('SUBMITTED',job,tag,flush=True)


def collect(state):
    rows=[]
    for task in state['tasks']:
        d=Path(task.get('directory','/nonexistent'));p=d/'results.json'
        if not p.exists():continue
        r=json.loads(p.read_text())
        rows.append({'tag':task['tag'],'parent':task['parent'],'category':task['category'],'q':task['q'],
          'job':task.get('job'),'slurm_status':task['status'],'status':r['status'],'benchmarks':r.get('benchmarks'),
          'error':r.get('error'),'compute_ledger':r.get('compute_ledger'),'sft_exposure':r.get('sft_exposure'),
          'curve':json.loads((d/'learning-curve.json').read_text()) if (d/'learning-curve.json').exists() else None})
    write_json(ROOT/'observations.json',rows)
    successful=[r for r in rows if r['slurm_status']=='completed' and r['status']=='completed']
    if successful:
        for r in sorted(successful,key=lambda r:r['benchmarks']['overall'],reverse=True)[:5]:
            dst=ROOT/'protected'/r['tag'];src=BASE/'chatsft_checkpoints'/r['tag']
            if not dst.exists():
                dst.mkdir();hashes={}
                for name in ['model_000148.pt','meta_000148.json','runner_000148.json']:
                    shutil.copyfile(src/name,dst/name);hashes[name]=sha256(dst/name)
                write_json(dst/'provenance.json',r);write_json(dst/'SHA256SUMS.json',hashes)
    write_json(ROOT/'summary.json',{'at':datetime.now().astimezone().isoformat(),
      'parents':dict(Counter(p['status'] for p in state['parents'])),
      'sft':dict(Counter(t['status'] for t in state['tasks'])),
      'best_final':max(successful,key=lambda r:r['benchmarks']['overall']) if successful else None,
      'limitations':'Observed checkpoint maxima on validation, not proven recipe optima. Curves share a 148-step schedule.'})


def controller():
    design=json.loads((ROOT/'design.json').read_text());validate_environment(design);start=time.monotonic()
    with FileLock(str(ROOT/'controller.lock'),timeout=0):
        state=json.loads((ROOT/'state.json').read_text());state['controllers'].append(os.environ['SLURM_JOB_ID'])
        while True:
            records=state['parents']+state['tasks']+state['baseline']
            pending=[r for r in records if r['status']=='submitted']
            known=Slurm(design['settings']['slurm']).query([r['job'] for r in pending]) if pending else {}
            for item in pending:
                job=known.get(item['job'],{});status=job.get('state')
                if status in ['COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL']:
                    item['slurm_evidence']=job
                    item['status']='completed' if status=='COMPLETED' and (Path(item['directory'])/'verified.json').exists() else 'failed'
            live=subprocess.check_output(['squeue','-h','-u',str(os.getuid()),'-p','champollion','-o','%i'],text=True).split()
            slots=max(0,min(15-len(live),15-sum(r['status']=='submitted' for r in records)))
            now=datetime.now().astimezone()
            # New parents and ready old-parent SFT proceed concurrently.
            for parent in state['parents']:
                if slots and parent['kind']=='new' and parent['status']=='ready' and now<PARENT_CUTOFF:
                    submit(design,parent);slots-=1;write_json(ROOT/'state.json',state)
            for baseline in state['baseline']:
                if slots and baseline['status']=='ready' and now<EVAL_CUTOFF:
                    parent=next(p for p in state['parents'] if p['id']==baseline['parent']);submit(design,parent,baseline=baseline);slots-=1;write_json(ROOT/'state.json',state)
            # Fair shared-panel first: global coverage is not sacrificed for repeats/local exploitation.
            available={p['id']:p for p in state['parents'] if p['status']=='completed'}
            unfinished_first=any(t['slot']<40 and t['status'] in ['ready','submitted'] for t in state['tasks'])
            for task in sorted(state['tasks'],key=lambda t:(t['slot']>=40,t['slot'],t['parent'])):
                if not slots or now>=SFT_CUTOFF:break
                if task['status']!='ready' or task['parent'] not in available:continue
                if task['slot']>=40 and unfinished_first:continue
                submit(design,available[task['parent']],task);slots-=1;write_json(ROOT/'state.json',state)
            collect(state);write_json(ROOT/'state.json',state)
            pending=any(r['status']=='submitted' for r in state['parents']+state['tasks']+state['baseline'])
            ready=any(t['status']=='ready' for t in state['tasks'])
            if not pending and (not ready or now>=SFT_CUTOFF):
                state['status']='finished' if not ready else 'cutoff';write_json(ROOT/'state.json',state);return
            if time.monotonic()-start>10500:
                state['successor']=subprocess.check_output(['sbatch','--parsable',f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                  f'--chdir={Path.cwd()}','--job-name=final_controller',f'--output={ROOT}/logs/controller-%j.log',
                  'runs/slurm_final_controller.sh'],text=True).strip();write_json(ROOT/'state.json',state);return
            time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','controller','worker']);p.add_argument('--directory',type=Path);a=p.parse_args()
    {'setup':setup,'controller':controller,'worker':lambda:worker(a.directory)}[a.mode]()
