"""Register narrowly scoped confirmations and retry pre-training validation errors."""
import copy
import json
import os
from pathlib import Path
import shutil
from filelock import FileLock
from scripts.run_experiment import write_json
from runs.overnight_screen import ROOT


def main():
    with FileLock(str(ROOT/'screening.lock'),timeout=0):
        path=ROOT/'screening-workflow.json';state=json.loads(path.read_text())
        shutil.copyfile(path,ROOT/f'pre-followup-{os.environ["SLURM_JOB_ID"]}.json')
        retries=[]
        for row in state['cases']:
            for child in row.get('children',[]):
                p=ROOT/'executions'/child['tag']/'results.json'
                if not p.exists():continue
                result=json.loads(p.read_text())
                if result.get('status')!='failed':continue
                assert 'Reuse requires the original domain validation builds and settings' in result.get('error','')
                assert result.get('stages',{}).get('sft',{}).get('status') not in ['running','completed']
                previous=copy.deepcopy(child)
                child.setdefault('previous_attempts',[]).append(previous)
                child['tag']+='-recovery1';child['status']='ready';child.pop('job',None);child.pop('reason',None)
                retries.append(previous['tag'])
        followups=[]
        # Complete both-source-share screening and independent parent checks for
        # the strongest pure-FM filter signal. Same seed 42 by frozen recipe.
        for name,label,p,force in [
            ('finemath-25-0-80-20','25',[0,.8,.2],False),
            ('finemath-25-0-60-40','25',[0,.6,.4],False),
            ('finemath-reference-0-60-40','reference',[0,.6,.4],False),
            ('finemath-25-confirm-0-100-0','25',[0,1,0],True),
            ('finemath-reference-confirm-0-100-0','reference',[0,1,0],True),
        ]:
            if any(r['id']==name for r in state['cases']):continue
            record={'id':name,'source':'finemath','label':label,'p':p,'priority':1,
                    'stage':'waiting_analysis','force_new_parent':force,
                    'confirmation':force,'rationale':'Follow-up to observed +2.18pp mean pure-FM25 effect; cross-share check and independent parent repeat before D*'}
            followups.append(record);state['cases'].append(record)
        state.pop('error',None);state['status']='running_recovery_and_confirmations'
        write_json(ROOT/'filter-confirmation-plan.json',{'new_cases':followups,'retry_without_training':retries,
            'predeclared_rule':'Require positive FM25 effect at pure/.8/.6 FM; confirm pure-FM effect on independent parent; compare common 18 q, not maxima.',
            'seed':42,'no_bayesian_optimization':True})
        write_json(path,state)
        print('RETRIES',len(retries),'FOLLOWUPS',len(followups),flush=True)


if __name__=='__main__':main()
