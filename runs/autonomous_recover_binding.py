"""Register explicit reruns of pre-compute GPU visibility failures, preserving evidence."""
import copy
import json
from pathlib import Path
from filelock import FileLock
from runs.final_autonomous import register,reconcile,save
from runs.final_phase_campaign import load_design
from mixture_optimization.campaign_slurm import Slurm


def main():
    root=Path('/vast/alili/cs433-final-autonomous-20261217')
    with FileLock(str(root/'control.lock'),timeout=15):
        state=json.loads((root/'state.json').read_text());initial=load_design(root/'initial.json')
        reconcile(root,state,Slurm({}))
        # Training failures have no retry until explicitly reviewed. New recipe
        # IDs link intentional identical reruns to the failed original trial.
        recovered=set()
        for attempt in list(state['attempts'].values()):
            if attempt['state']!='FAILED':continue
            files=list((root/'slurm').glob(f"*-{attempt['job']}.out"))
            if len(files)!=1:continue
            text=files[0].read_text()
            if 'Expose exactly ' not in text:continue
            if attempt['operation']!='train':continue # bounded standard eval retries
            trial=copy.deepcopy(state['trials'][attempt['trial']]);newid=trial['id']+'-sitebind'
            if newid in state['trials'] or attempt['trial'] in recovered:continue
            assert not (root/'runs'/attempt['output']/'training.json').exists(), 'Unexpected partial training evidence'
            trial['id']=newid
            register(root,initial,state,{'reason':'Site allocated 8 visible GPUs for a four-rank RL request; failure before training. Expose allocated subset via site wrapper.',
                'control':attempt['trial'],'repeat_of':attempt['trial'],'trial':trial})
            recovered.add(attempt['trial'])
        save(root,state)
        print('Registered binding recoveries:',sorted(recovered),flush=True)


if __name__=='__main__':main()
