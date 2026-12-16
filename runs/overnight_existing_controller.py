"""Run only the predefined fixed-panel extension; never adaptive acquisition."""
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import time
from filelock import FileLock
from mixture_optimization.campaign import Campaign,require
from mixture_optimization.campaign_slurm import Slurm,refresh,status
from runs.filtered_controller_resume import install_worker_cleanup,normalize_waiting_children
from scripts.filtered_cluster_controller import cli,PROD
from scripts.run_experiment import write_json

ROOT=Path('/vast/alili/cs433-overnight-20261215')
CUTOFF='2026-12-16T08:00:00+01:00'


def main():
    install_worker_cleanup();start=time.monotonic()
    with FileLock(str(ROOT/'existing.lock'),timeout=0):
        path=ROOT/'existing-workflow.json'
        state=json.loads(path.read_text()) if path.exists() else {'stage':'append','jobs':[]}
        state['jobs'].append(os.environ['SLURM_JOB_ID'])
        extension=json.loads((ROOT/'existing-extension.json').read_text());ids=[r['experiment_id'] for r in extension['children']]
        if state['stage']=='append':
            cli('append','--campaign',PROD,'--batch',ROOT/'existing-extension.json');state['stage']='running'
        write_json(path,state)
        try:
            while True:
                if datetime.now().astimezone()>=datetime.fromisoformat(CUTOFF):
                    state['stage']='cutoff';write_json(path,state);return
                # Disjoint slot budgets: this extension <=8, screening <=7.
                # Avoid a race between independent submitters counting free slots.
                cli('set-concurrency','--campaign',PROD,'8')
                cli('launch','--campaign',PROD,'--ids',*ids,'--submit','--once')
                c=Campaign(PROD)
                with c.lock:
                    refresh(c,Slurm(c.settings['slurm']));view=normalize_waiting_children(status(c),c.state['requests']);rows=[r for r in view['rows'] if r['logical_id'] in ids]
                    state['counts']={s:sum(r['status']==s for r in rows) for s in set(r['status'] for r in rows)}
                    write_json(path,state)
                    bad=[r for r in rows if r['status'] in ['failed','runner_incomplete','incompatible_result']]
                    require(not bad,f'Existing checkpoint comparisons require review: {bad}')
                if all(r['status']=='completed' for r in rows):
                    cli('collect','--campaign',PROD);state['stage']='finished';write_json(path,state);return
                if (ROOT/'existing-handoff.request').exists():
                    (ROOT/'existing-handoff.request').unlink()
                    state['handoff']='operational_successor';write_json(path,state);return
                if time.monotonic()-start>10500:
                    state['successor']=subprocess.check_output(['sbatch','--parsable',f'--dependency=afterok:{os.environ["SLURM_JOB_ID"]}',
                      f'--chdir={Path.cwd()}','--job-name=overnight_existing_controller',f'--output={ROOT}/logs/existing-%j.log',
                      'runs/slurm_overnight_existing.sh'],text=True).strip();write_json(path,state);return
                time.sleep(45)
        except BaseException as e:
            state['error']=repr(e);write_json(path,state);raise


if __name__=='__main__':main()
