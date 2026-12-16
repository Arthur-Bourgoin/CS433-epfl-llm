"""Fixed top-five budget allocation and top-two size study. No repeated controls."""
import argparse
from collections import Counter
import copy
from datetime import datetime
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from filelock import FileLock
from mixture_optimization.campaign import checkpoint_ref, runner_config
from mixture_optimization.campaign_inputs import source_identity, tokenizer_fingerprints, benchmark_identity, prepared_manifest, verify_pretraining_spec
from mixture_optimization.campaign_slurm import Slurm
from mixture_optimization.design import digest
from scripts.experiment_checkpoints import load_completed, read_checkpoint, sha256
from scripts.plan_budget import build_model, stage_cost
from scripts.run_experiment import plan, run_experiment, write_json

ROOT=Path('/vast/alili/cs433-size-budget-20261216')
PRIOR=Path('/vast/alili/cs433-final-20261216')
BASE=Path('/vast/alili/cs433-stage1/data')
BUDGET=3_000_000_000_000_000_000
BATCH_TOKENS=524288
PARENT_CUTOFF=datetime.fromisoformat('2026-12-17T01:00:00+01:00')
CHILD_CUTOFF=datetime.fromisoformat('2026-12-17T03:00:00+01:00')


def horizons(depth, fraction):
    model=build_model({'depth':depth,'aspect_ratio':64,'head_dim':128,'max_seq_len':1024,'window_pattern':'L'})
    step_cost=int(model.estimate_flops())*BATCH_TOKENS
    share=Fraction(str(fraction))
    parent=int(Fraction(BUDGET)*(1-share)//step_cost)
    child=int(Fraction(BUDGET)*share//step_cost)
    assert parent>0 and child>0 and (parent+child)*step_cost<=BUDGET
    return {'depth':depth,'width':model.config.n_embd,'flops_per_token':int(model.estimate_flops()),
            'pretrain_steps':parent,'sft_steps':child,'pretrain_flops':parent*step_cost,
            'sft_flops':child*step_cost,'total_flops':(parent+child)*step_cost,
            'requested_sft_fraction':float(share),'actual_sft_fraction':child/(parent+child)}


def setup():
    assert not (ROOT/'design.json').exists(),'Immutable design already exists'
    old=json.loads((PRIOR/'design.json').read_text())
    state=json.loads((PRIOR/'state.json').read_text());assert state['status']=='finished'
    obs=json.loads((PRIOR/'observations.json').read_text())
    top=sorted([r for r in obs if r['slurm_status']=='completed' and r['status']=='completed'],key=lambda r:(-r['benchmarks']['overall'],r['tag']))[:5]
    assert len(top)==5
    files=copy.deepcopy(old['files'])
    # Check all SFT input identities as well, not merely the pretraining builds.
    sft_fingerprints={}
    for alias in ['gsm8k','tinygsm','metamathqa','mbpp','magicoder_filtered','smoltalk_filtered']:
        _,m,stamps,_=prepared_manifest(BASE,alias,'sft');files.update(stamps);sft_fingerprints[alias]=m['fingerprint']
    settings=copy.deepcopy(old['settings']);parents={};children=[];references=[]
    for rank,row in enumerate(top,1):
        prior_parent=next(p for p in old['parents'] if p['id']==row['parent'])
        original=json.loads((PRIOR/'executions'/row['tag']/'config.json').read_text())
        ck=load_completed(BASE,checkpoint_ref(row['tag'],'sft',148),old['tokenizer']) if rank<=2 else None
        references.append({'rank':rank,'tag':row['tag'],'p':prior_parent['p'],'q':row['q'],
                           'aliases':prior_parent['aliases'],'scores':row['benchmarks'],'config':original})
        variants=[(12,x,'allocation') for x in [.05,.08,.10]]
        if rank<=2:variants += [(10,.02,'size'),(14,.02,'size')]
        for depth,fraction,axis in variants:
            h=horizons(depth,fraction)
            identity={'depth':depth,'fraction':fraction,'p':prior_parent['p'],'aliases':prior_parent['aliases']}
            pid='sb-parent-'+digest(identity)[:16]
            recipe=copy.deepcopy(old['recipe']);recipe['architecture'].update(depth=depth,width=h['width'])
            recipe['pretraining'].update(iterations=h['pretrain_steps'],save_every=-1)
            recipe['sft'].update(iterations=h['sft_steps'],target_budget_fraction=fraction,save_every=-1)
            recipe['sft']['candidate_pool_target_tokens']=int((Fraction(11,10)*h['sft_steps']*512*1025).__ceil__())
            for name,key in [('pretraining','pretrain'),('sft','sft')]:
                recipe[name]['planned_tokens']=h[key+'_steps']*BATCH_TOKENS
                recipe[name]['planned_flops']=h[key+'_flops']
            local_settings=copy.deepcopy(settings);local_settings['pretraining_aliases']=prior_parent['aliases']
            if pid not in parents:
                config=runner_config(recipe,local_settings,{'p':prior_parent['p']},'pretrain',pid)
                config['evaluation']['loss_sources']=original['evaluation']['loss_sources']
                resolved=plan(copy.deepcopy(config));assert resolved['planned_compute']['total_flops']==h['pretrain_flops']
                for source,alias in prior_parent['aliases'].items():
                    _,m,_,_=prepared_manifest(BASE,alias,'pretrain')
                    verify_pretraining_spec(m,source,alias,recipe,benchmark_identity(recipe))
                parents[pid]={'tag':pid,'p':prior_parent['p'],'aliases':prior_parent['aliases'],'horizons':h,
                              'recipe':recipe,'settings':local_settings,'config':config,'status':'ready','axis':axis}
            cid=f'sb-top{rank}-d{depth}-sft{round(100*fraction):02}'
            config=runner_config(recipe,local_settings,{'q':row['q']},'sft',cid,parent_attempt=pid)
            config['checkpoint']['step']=h['pretrain_steps']
            config['evaluation']=copy.deepcopy(original['evaluation'])
            config['sft']['save_steps']=sorted({min(148,h['sft_steps']//2),h['sft_steps']//2})
            children.append({'tag':cid,'parent':pid,'rank':rank,'axis':axis,'q':row['q'],'config':config,
                             'horizons':h,'reference_tag':row['tag'],'status':'ready'})
    assert len(parents)==16 and len(children)==19
    assert sum(c['axis']=='size' for c in children)==4
    # Create a separate immutable rollback candidate before any new admissions.
    best=top[0]['tag'];source=BASE/'chatsft_checkpoints'/best;dst=ROOT/'protected/reference-best'
    dst.mkdir(parents=True,exist_ok=True)
    for name in ['model_000148.pt','meta_000148.json','runner_000148.json']:
        shutil.copyfile(source/name,dst/name);assert sha256(source/name)==sha256(dst/name)
    shutil.copytree(BASE/'tokenizer',dst/'tokenizer')
    write_json(dst/'reference.json',references[0])
    write_json(dst/'SHA256SUMS.json',{str(p.relative_to(dst)):sha256(p) for p in dst.rglob('*') if p.is_file()})
    design={'parents':list(parents.values()),'children':children,'references':references,'files':files,
       'source':source_identity(),'tokenizer':tokenizer_fingerprints(BASE),'sft_fingerprints':sft_fingerprints,
       'benchmark':benchmark_identity(old['recipe']),'recipe':old['recipe'],'slurm':settings['slurm'],
       'budget':BUDGET,'seed':42,'concurrency':15,'parent_cutoff':PARENT_CUTOFF.isoformat(),'child_cutoff':CHILD_CUTOFF.isoformat(),
       'notes':'Fresh independently scheduled parents for all changed horizons; no d12 repeats; shared exact parents across q. Fixed 512x1024 global batch, warmup_steps=40, same fractional warmdown. Width=64*depth. Floor both stage allocations; unused sub-step budget retained.'}
    write_json(ROOT/'design.json',design)
    write_json(ROOT/'state.json',{'parents':list(parents.values()),'children':children,'controllers':[],'status':'ready'})
    print(json.dumps({'parents':len(parents),'children':len(children),'horizons':[horizons(d,f) for d,f in [(10,.02),(14,.02),(12,.05),(12,.08),(12,.10)]]},indent=2))


def validate(design):
    assert source_identity()==design['source']
    assert tokenizer_fingerprints(BASE)==design['tokenizer']
    assert benchmark_identity(design['recipe'])==design['benchmark']
    for rel,expected in design['files'].items():
        s=(BASE/rel).stat();assert [s.st_size,s.st_mtime_ns]==expected,rel


def worker(directory):
    design=json.loads((ROOT/'design.json').read_text());validate(design)
    task=json.loads((directory/'task.json').read_text());config=json.loads((directory/'config.json').read_text())
    import torch
    assert torch.cuda.device_count()==8
    if config['mode']=='sft':
        parent=load_completed(BASE,config['checkpoint'],design['tokenizer'],8)
        resolved=plan(copy.deepcopy(config),parent)
        assert resolved['planned_compute']['total_flops']==task['horizons']['total_flops']<=BUDGET
    run_experiment(directory/'config.json',BASE)
    result=json.loads((directory/'results.json').read_text());assert result['status']=='completed'
    step=config['pretraining' if config['mode']=='pretrain' else 'sft']['iterations']
    ck=load_completed(BASE,checkpoint_ref(config['experiment_id'],'base' if config['mode']=='pretrain' else 'sft',step),design['tokenizer'],8)
    assert ck.ledger['train_flops']==result['compute_ledger']['train_flops']<=BUDGET
    if config['mode']=='sft':
        assert sum(bool(l.strip()) for l in (directory/'outputs.jsonl').open())==638
        curves=[]
        from runs.final_campaign import evaluate
        for checkpoint_step in config['sft'].get('save_steps',[]):
            mid=read_checkpoint(BASE,'sft',config['experiment_id'],checkpoint_step)
            evidence=evaluate(mid.spec,directory/f'eval-{checkpoint_step:04}')
            mid.verify_unchanged()
            curves.append({'step':checkpoint_step,'score':evidence['summary']['final_score'],'train_flops':mid.ledger['train_flops']})
        write_json(directory/'curve.json',{'points':curves,'final_step':step,'schedule_note':'Intermediate checkpoints from the full independently recalibrated horizon, not shorter independent runs.'})
    write_json(directory/'verified.json',{'job':os.environ['SLURM_JOB_ID'],'status':'completed','config_sha256':sha256(directory/'config.json')})


def submit(item,parent=False):
    directory=ROOT/'executions'/item['tag'];directory.mkdir(parents=True,exist_ok=True)
    write_json(directory/'config.json',item['config']);write_json(directory/'task.json',item)
    args=['sbatch','--parsable','--partition=champollion','--nodes=1','--ntasks=1','--exclusive',
          '--gres=gpu:nvidia_a100-sxm4-80gb:8','--cpus-per-task=64','--mem=512G',
          '--time=02:00:00' if parent else '--time=01:00:00',f'--chdir={Path.cwd()}',
          f'--job-name={item["tag"]}',f'--output={directory}/slurm-%j.out','runs/slurm_size_budget_worker.sh',str(directory)]
    write_json(directory/'submission.json',{'status':'submitting','argv':args})
    job=subprocess.check_output(args,text=True).strip().split(';')[0];assert job.isdecimal()
    item.update(job=job,status='submitted',directory=str(directory))
    write_json(directory/'submission.json',{'status':'submitted','job':job,'argv':args});print('SUBMITTED',job,item['tag'],flush=True)


def collect(state):
    rows=[]
    for child in state['children']:
        directory=Path(child.get('directory','/nonexistent'));path=directory/'results.json'
        if not path.exists():continue
        r=json.loads(path.read_text());row={k:child[k] for k in ['tag','parent','rank','axis','reference_tag','horizons','q','status']}
        row.update(benchmarks=r.get('benchmarks'),error=r.get('error'),runtime=r.get('runtime'),compute_ledger=r.get('compute_ledger'),
                   sft_exposure=r.get('sft_exposure'),pretrain_exposure=r.get('pretrain_exposure'))
        rows.append(row)
        if child['status']=='completed':
            step=child['horizons']['sft_steps'];src=BASE/'chatsft_checkpoints'/child['tag'];dst=ROOT/'protected'/child['tag']
            if not dst.exists():
                dst.mkdir()
                for name in [f'model_{step:06d}.pt',f'meta_{step:06d}.json',f'runner_{step:06d}.json']:
                    shutil.copyfile(src/name,dst/name);assert sha256(src/name)==sha256(dst/name)
                write_json(dst/'provenance.json',row)
    write_json(ROOT/'observations.json',rows)
    write_json(ROOT/'summary.json',{'at':datetime.now().astimezone().isoformat(),
        'parents':dict(Counter(r['status'] for r in state['parents'])),
        'children':dict(Counter(r['status'] for r in state['children'])),'no_repetitions':True})


def controller():
    design=json.loads((ROOT/'design.json').read_text());validate(design);start=time.monotonic()
    with FileLock(str(ROOT/'controller.lock'),timeout=0):
        state=json.loads((ROOT/'state.json').read_text());state['controllers'].append(os.environ['SLURM_JOB_ID'])
        while True:
            records=state['parents']+state['children'];pending=[r for r in records if r['status']=='submitted']
            known=Slurm(design['slurm']).query([r['job'] for r in pending]) if pending else {}
            for item in pending:
                job=known.get(item['job'],{});status=job.get('state')
                if status in ['COMPLETED','FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL']:
                    item['slurm']=job;item['status']='completed' if status=='COMPLETED' and (Path(item['directory'])/'verified.json').exists() else 'failed'
            live=subprocess.check_output(['squeue','-h','-u',str(os.getuid()),'-p','champollion','-o','%i'],text=True).split()
            slots=max(0,min(15-len(live),15-sum(r['status']=='submitted' for r in records)));now=datetime.now().astimezone()
            parents={r['tag']:r for r in state['parents']}
            # Start SFT as soon as its exact shorter/size-changed parent finishes.
            for child in state['children']:
                if slots and child['status']=='ready' and parents[child['parent']]['status']=='completed' and now<CHILD_CUTOFF:
                    submit(child);slots-=1;write_json(ROOT/'state.json',state)
                if child['status']=='ready' and parents[child['parent']]['status']=='failed':child['status']='blocked_parent'
            for parent in sorted(state['parents'],key=lambda r:(r['axis']!='size',r['tag'])):
                if slots and parent['status']=='ready' and now<PARENT_CUTOFF:
                    submit(parent,True);slots-=1;write_json(ROOT/'state.json',state)
            collect(state);write_json(ROOT/'state.json',state)
            active=any(r['status']=='submitted' for r in records)
            ready=any(r['status']=='ready' for r in records)
            if not active and (not ready or now>=CHILD_CUTOFF):
                state['status']='finished' if not ready else 'cutoff';write_json(ROOT/'state.json',state);return
            if time.monotonic()-start>10500:
                state['successor']=subprocess.check_output(['sbatch','--parsable',f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                    f'--chdir={Path.cwd()}','--job-name=size_budget_controller',f'--output={ROOT}/logs/controller-%j.log',
                    'runs/slurm_size_budget_controller.sh'],text=True).strip();write_json(ROOT/'state.json',state);return
            time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['setup','controller','worker']);parser.add_argument('--directory',type=Path)
    args=parser.parse_args();{'setup':setup,'controller':controller,'worker':lambda:worker(args.directory)}[args.mode]()
