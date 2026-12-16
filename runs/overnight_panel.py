"""Predeclare common filtering panel and empirical existing-parent comparisons."""
import copy
import json
from pathlib import Path
import numpy as np
from mixture_optimization.campaign import Campaign, merge_batch
from mixture_optimization.design import digest, Q_SOURCES
from mixture_optimization.sampling import candidate_pool, Maximin, simplex_key

ROOT=Path('/vast/alili/cs433-overnight-20261215')
PROD=Path('/vast/alili/cs433-stage1-filtered/production')


def main():
    c=Campaign(PROD);obs=json.loads((PROD/'observations.json').read_text())['observations']
    ranked=sorted(obs,key=lambda r:r['scores_pp']['overall'],reverse=True)
    selected=[];keys=set()
    def add(q,category):
        key=simplex_key(q)
        if key in keys:return False
        keys.add(key);selected.append({'q':list(q),'q_id':'q-'+digest(key)[:20],'category':category});return True
    # Five best distinct recipes plus the historical math anchor.
    for r in ranked:
        if len(selected)==5:break
        add(r['q'],'strong')
    add([.025,.35,.4,.005,.07,.15],'strong')
    assert len(selected)==6
    strategies=[[0,.3,.2,0,.3,.2],[.015,.08,.08,.02,.65,.155],
                [.1,.1,.1,.1,.1,.5],[.5,.1,.1,.1,.1,.1]]
    for q in strategies:assert add(q,'contrasting')
    sampling=c.manifest['config']['sampling']
    candidates,_=candidate_pool(Q_SOURCES,[r['q'] for r in selected],sampling,np.random.default_rng(43320261215))
    selector=Maximin(candidates)
    for i in range(len(selected)):selector.add(i)
    for _ in range(8):add(candidates[selector.choose(np.ones(len(candidates),dtype=bool))].tolist(),'global_maximin')
    assert len(selected)==18 and len(keys)==18
    panel={'seed':43320261215,'source_order':list(Q_SOURCES),'recipes':selected,
           'repetitions':[selected[0]['q_id'],selected[5]['q_id']],
           'rule':'18 distinct recipes frozen before new filtering outcomes; repeat winner and historical math anchor, seed 42',
           'global_sampling':sampling,'no_bayesian_proposals':True}
    path=ROOT/'panel.json'
    if path.exists():assert json.loads(path.read_text())==panel
    else:path.write_text(json.dumps(panel,indent=2)+'\n')
    desired=['joint_mixture_filtered-P-0-1-0-r01','joint_mixture_filtered-P-0-1-0-r02',
             'joint_mixture_filtered-P-0-19-1-r01','joint_mixture_filtered-P-0-9-1-r01',
             'joint_mixture_filtered-P-0-4-1-r01','joint_mixture_filtered-P-1-19-0-r01']
    # Bridge all fixed common recipes on the six relevant existing physical parents.
    mixtures={};children=[];reused=[]
    for pid in desired:
        assert c.accepted_parent(pid,Path(c.state['freeze']['base']))
        for item in selected:
            qid=item['q_id'];existing=[r for r in c.children.values() if r['parent_id']==pid and r['q_id']==qid]
            if existing:reused.append(existing[0]['experiment_id']);continue
            m=copy.deepcopy(c.mixtures[qid]) if qid in c.mixtures else {
                'q_id':qid,'q':item['q'],'q_identity':list(simplex_key(item['q'])),'kind':'common','anchor':None,'stratum':item['category'],'exposure':{}}
            mixtures[qid]=m
            children.append({'experiment_id':f'{pid}-{qid}-r01','parent_id':pid,'p_id':c.parents[pid]['p_id'],
                'q_id':qid,'q':item['q'],'kind':m['kind'],'tranche':'mandatory','repetition_index':1,'repeat_of':None,
                'training_seed':42,'extra_slot':None})
    # Exact winner on original and independent pure FM parents has priority in this fixed panel.
    # An explicit repeat on the original parent tests execution reproducibility.
    pid=desired[0];qid=selected[0]['q_id'];old=[r for r in c.children.values() if r['parent_id']==pid and r['q_id']==qid]
    assert old
    index=max(r['repetition_index'] for r in old)+1
    original=next(r for r in old if r['repetition_index']==1)
    row=copy.deepcopy(original);row.update(experiment_id=f'{pid}-{qid}-r{index:02}',kind='repeat',repetition_index=index,repeat_of=original['experiment_id'])
    children.insert(0,row)
    extension={'schema_version':1,'campaign_id':c.state['campaign_id'],'base_design_id':c.state['base_design_id'],
       'recipe_id':c.state['recipe_id'],'data_id':c.state['freeze']['data_id'],'batch_id':'overnight-fixed-panel','round':2,
       'parents':[],'sft_mixtures':list(mixtures.values()),'children':children}
    merge_batch(copy.deepcopy(c.manifest),extension,c.state['recipe_id'],c.state['campaign_id'])
    (ROOT/'existing-extension.json').write_text(json.dumps(extension,indent=2)+'\n')
    (ROOT/'panel-reuse.json').write_text(json.dumps({'new_children':len(children),'reused_comparisons':reused,'parents':desired},indent=2)+'\n')
    # Explicit nested lattice backlog; not a launch authorization without D*.
    a=[(fw,100-fw-cp,cp) for fw in [0,10,20] for cp in range(0,41-fw,10)]
    b=[(0,95,5),(0,85,15),(5,95,0),(5,90,5),(5,85,10),(5,80,15),(10,85,5),(15,85,0),(15,80,5)]
    full=[(fw,100-fw-cp,cp) for fw in range(0,21,5) for cp in range(0,41-fw,5)]
    cc=[p for p in full if p not in a+b]
    assert len(a)==12 and len(b)==9 and len(cc)==14 and len(set(a+b+cc))==35
    (ROOT/'grid-backlog.json').write_text(json.dumps({'status':'not_frozen_pending_filter_evidence','A':a,'B':b,'C':cc,'no_bayesian_optimization':True},indent=2)+'\n')
    print('FIXED_PANEL',len(selected),'NEW_CHILDREN',len(children),'REUSED',len(reused),flush=True)


if __name__=='__main__':main()
