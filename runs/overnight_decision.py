"""Conservative evidence gate and predefined grid; no surrogate acquisition."""
import copy
from datetime import datetime
import json
from pathlib import Path
import time
import os
import subprocess
import numpy as np
from filelock import FileLock
from mixture_optimization.design import digest,Q_SOURCES
from mixture_optimization.sampling import simplex_key,candidate_pool,Maximin
from scripts.run_experiment import write_json

ROOT=Path('/vast/alili/cs433-overnight-20261215')
REF={'fineweb':'fineweb_edu2_joint15','finemath':'finemath_joint64','codeparrot':'codeparrot_joint10'}
CUTOFF=datetime.fromisoformat('2026-12-16T04:30:00+01:00')


def decision(comparisons):
    # Require moderate comparisons across the intended shares, not a pure-FM
    # result alone or a single maximum. Repeated q are supporting evidence only.
    required=['finemath-90-0-100-0','finemath-75-0-100-0','finemath-75-0-80-20',
              'fineweb-2p5-5-95-0','fineweb-2p5-10-90-0','fineweb-2p5-20-80-0',
              'codeparrot-1p75-0-90-10','codeparrot-1p75-0-80-20']
    mapping={r['case']:r for r in comparisons}
    if not set(required)<=mapping.keys():return None,{'reason':'missing required matched panels','missing':sorted(set(required)-mapping.keys())}
    followup=ROOT/'filter-confirmation-plan.json'
    if followup.exists():
        confirmation_ids=['finemath-25-0-100-0','finemath-25-0-80-20','finemath-25-0-60-40','finemath-25-confirm-0-100-0']
        missing=[k for k in confirmation_ids if k not in mapping]
        if missing:return None,{'reason':'await independent FM25 and full-region matched confirmations','missing':missing}
        checks=[mapping[k] for k in confirmation_ids]
        if all(r['mean']['overall']>=1 and r['median']['overall']>=.5 and r['wins']>=12 for r in checks):
            aliases=REF.copy();aliases['finemath']='overnight_finemath_25'
            return aliases,{'selected_change':{'source':'finemath','label':'25'},
                'rule':'>=1pp mean, >=0.5pp median, >=12/18 wins at FM 60/80/100% and independent pure-FM parent confirmation',
                'comparisons':confirmation_ids,'provisional':True,
                'uncertainty':'Two physical pure-FM treatment/reference parents, one per other share; limited independent repetition. q pairs are not independent parent samples.',
                'other_sources':'Unchanged references; do not combine unconfirmed filters'}
    proposals={'finemath':('75',['finemath-75-0-100-0','finemath-75-0-80-20']),
               'fineweb':('2.5',['fineweb-2p5-5-95-0','fineweb-2p5-10-90-0','fineweb-2p5-20-80-0']),
               'codeparrot':('1.75',['codeparrot-1p75-0-90-10','codeparrot-1p75-0-80-20'])}
    supported=[];ambiguous=[]
    if mapping['finemath-90-0-100-0']['mean']['overall']>.5:
        ambiguous.append('finemath90_only_screened_at_pure_share')
    for source,(label,ids) in proposals.items():
        rows=[mapping[i] for i in ids]
        if all(r['mean']['overall']>=1.0 and r['median']['overall']>=.5 and r['wins']>=12 for r in rows):
            supported.append((min(r['mean']['overall'] for r in rows),source,label))
        elif any(r['mean']['overall']>.5 for r in rows):ambiguous.append(source)
    # Do not freeze the references while a completed aggressive treatment shows
    # a promising effect that is not supported across the intended share range.
    for row in comparisons:
        if row['case'] not in required and row['mean']['overall']>.5:
            ambiguous.append('additional_promising_filter:'+row['case'])
    if not supported and ambiguous:return None,{'reason':'mixed filtering evidence; continue comparisons, do not freeze an arbitrary grid','sources':ambiguous}
    aliases=REF.copy();reason={'rule':'Choose capacity-rich reference for ties; require mean>=1pp, median>=0.5pp, >=12/18 wins at each screened share for a change.',
        'provisional':True,'uncertainty':'Single physical parent per treatment; q pairs are correlated. No independent filter-effect confirmation yet.',
        'comparisons':required,'deferred_filters':[]}
    if supported:
        # A single supported change avoids introducing an untested multi-filter interaction.
        _,source,label=max(supported);aliases[source]=f'overnight_{source}_{label.replace(".","p")}'
        reason['selected_change']={'source':source,'label':label}
        reason['deferred_filters']=[s for _,s,_ in supported if s!=source]+ambiguous
    else:reason['selected_change']='none; completed moderate filtering comparisons do not support a change'
    return aliases,reason


def design(aliases,reason):
    panel=json.loads((ROOT/'panel.json').read_text());obs=json.loads(Path('/vast/alili/cs433-stage1-filtered/production/observations.json').read_text())['observations']
    # Only historic round<=1 evidence informs Campaign 3 panel/local anchors.
    ranked=sorted([r for r in obs if r['round']<=1],key=lambda r:r['scores_pp']['overall'],reverse=True)
    strong=[];seen=set()
    for r in ranked:
        key=simplex_key(r['q'])
        if key not in seen:strong.append(r['q']);seen.add(key)
        if len(strong)==8:break
    sampling=panel['global_sampling'];rng=np.random.default_rng(43320261216)
    candidates,_=candidate_pool(Q_SOURCES,strong,sampling,rng);selector=Maximin(candidates)
    for i in range(8):selector.add(i)
    common=[{'q':q,'category':'strong_common'} for q in strong]
    for _ in range(12):common.append({'q':candidates[selector.choose(np.ones(len(candidates),dtype=bool))].tolist(),'category':'global_common'})
    grid=json.loads((ROOT/'grid-backlog.json').read_text());cases=[]
    for tranche in ['A','B','C']:
        for point in sorted(grid[tranche],key=lambda p:-p[1]):
            qrows=copy.deepcopy(common)
            for _ in range(10):qrows.append({'q':candidates[selector.choose(np.ones(len(candidates),dtype=bool))].tolist(),'category':'global_extra'})
            local=[];used={simplex_key(r['q']) for r in qrows}
            for delta in [.005,.01,.025,.05,.1]:
                for anchor in strong[:4]:
                    for i in range(6):
                        j=(i+1)%6
                        if anchor[j]<delta:continue
                        q=list(anchor);q[i]+=delta;q[j]-=delta;key=simplex_key(q)
                        if key not in used:used.add(key);local.append({'q':q,'category':'local_transfer','delta':delta})
                        if len(local)==8:break
                    if len(local)==8:break
                if len(local)==8:break
            assert len(local)==8;qrows+=local
            qrows+=[{**copy.deepcopy(qrows[0]),'category':'repeat'},{**copy.deepcopy(qrows[1]),'category':'repeat'}]
            for row in qrows:row['q_id']='q-'+digest(simplex_key(row['q']))[:20]
            assert len(qrows)==40 and len({r['q_id'] for r in qrows[:38]})==38
            cases.append({'id':'grid-'+tranche+'-'+'-'.join(map(str,point)),'phase':'mixture','tranche':tranche,
              'source':'fixed_collection','label':'reference','p':[x/100 for x in point],
              'priority':10+['A','B','C'].index(tranche),'stage':'waiting_analysis','q_plan':qrows})
    assert len(cases)==35
    fingerprints={};capacities={}
    historical=json.loads(Path('/vast/alili/cs433-stage1-filtered/production/capacity.json').read_text())['sources']
    for source,alias in aliases.items():
        m=json.loads((Path('/vast/alili/cs433-stage1/data/data')/alias/'manifest.json').read_text());fingerprints[source]=m['fingerprint']
        capacities[source]=historical[alias] if alias in historical else json.loads((ROOT/'prepared'/f'{alias}.json').read_text())['capacity']['sources'][alias]
    freeze={'aliases':aliases,'fingerprints':fingerprints,'capacities':capacities,'rationale':reason,
            'region':{'fineweb_max':.2,'finemath_min':.6},'created':datetime.now().astimezone().isoformat(),
            'no_bayesian_optimization':True}
    freeze['region_exposure']={}
    for source,maximum_share in [('fineweb',.2),('finemath',1.0),('codeparrot',.4)]:
        value=capacities[source]
        if source=='codeparrot' and aliases[source]!=REF[source]:maximum_share=.2
        freeze['region_exposure'][source]={'maximum_share':maximum_share,
           'nominal_lower_bound':maximum_share*3798990848/value['capped_tokens'],
           'worst_rank_lower_bound':maximum_share*3798990848/(8*min(value['rank_capped_tokens']))}
    # Restrictive CP filters lack evidence at 30–40%; narrow region explicitly,
    # rather than claim they are supported over an untested high-repetition range.
    if aliases['codeparrot']!=REF['codeparrot']:
        freeze['region']['codeparrot_max']=.2
        freeze['rationale']['region_change']='CP filter screened only through 20%; points above 20% deferred'
        for row in cases:
            if row['p'][2]>.2:row.update(stage='deferred_region',reason='Selected CP filter not supported above 20% share')
    write_json(ROOT/'dataset-freeze.json',freeze)
    write_json(ROOT/'campaign3-design.json',{'status':'frozen','cases':cases,'common_panel':common,
       'seed':43320261216,'global_per_parent':22,'distinct_per_parent':38,'repetitions':2,
       'no_bayesian_optimization':True,'dataset_freeze_sha':digest(freeze)})


def main():
    start=time.monotonic()
    with FileLock(str(ROOT/'decision.lock'),timeout=0):
        if (ROOT/'campaign3-design.json').exists():return
        while datetime.now().astimezone()<CUTOFF:
            path=ROOT/'screening-comparisons.json'
            data=json.loads(path.read_text()) if path.exists() else {'comparisons':[]}
            aliases,reason=decision(data['comparisons'])
            write_json(ROOT/'decision-status.json',{'reason':reason,'checked':datetime.now().astimezone().isoformat()})
            if aliases:
                design(aliases,reason);print('FROZEN',aliases,flush=True);return
            if time.monotonic()-start>10500:
                job=subprocess.check_output(['sbatch','--parsable',f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                  f'--chdir={Path.cwd()}','--job-name=overnight_decision',f'--output={ROOT}/logs/decision-%j.log',
                  'runs/slurm_overnight_decision.sh'],text=True).strip();print('SUCCESSOR',job,flush=True);return
            time.sleep(120)
        write_json(ROOT/'decision-status.json',{'status':'deferred','reason':'Insufficient completed cross-share filtering evidence before 04:30 cutoff; no arbitrary grid or Bayesian batch launched'})


if __name__=='__main__':main()
