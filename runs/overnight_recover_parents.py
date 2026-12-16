"""Explicit audited recovery of completed parents with post-run NFS shell failure.

Never changes the original Slurm job status or invents a completed job. Validates
all payloads and records a separate successful recovery job before child admission.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

from filelock import FileLock
from mixture_optimization.campaign import checkpoint_ref
from mixture_optimization.campaign_inputs import source_identity, tokenizer_fingerprints
from scripts.experiment_checkpoints import load_completed, sha256
from scripts.run_experiment import write_json
from runs.overnight_screen import ROOT, BASE


def main():
    with FileLock(str(ROOT/'screening.lock'),timeout=0):
        path=ROOT/'screening-workflow.json';state=json.loads(path.read_text())
        failed=[r for r in state['cases'] if r['stage']=='failed_parent']
        assert len(failed)==7, f'Unexpected recovery set: {len(failed)}'
        backup=ROOT/f'screening-before-recovery-{os.environ["SLURM_JOB_ID"]}.json'
        assert not backup.exists();shutil.copyfile(path,backup)
        records=[]
        for row in failed:
            directory=ROOT/'executions'/row['parent_tag']
            config=json.loads((directory/'config.json').read_text())
            result=json.loads((directory/'results.json').read_text())
            verified=json.loads((directory/'verified.json').read_text())
            assert config['mode']=='pretrain' and config['experiment_id']==row['parent_tag']
            assert result['status']=='completed' and result.get('error') is None
            assert verified['job']==row['parent_job'] and verified['config_sha256']==sha256(directory/'config.json')
            assert result['runtime']['job_id']==row['parent_job']
            assert source_identity()==row['source_identity']
            assert tokenizer_fingerprints(BASE)==row['tokenizer']
            for rel,expected in row['files'].items():
                stat=(BASE/rel).stat();assert [stat.st_size,stat.st_mtime_ns]==expected,rel
            log=(directory/f"slurm-{row['parent_job']}.out").read_text()
            assert 'runs/overnight_worker.sh: error reading input file: Stale file handle' in log
            assert 'Traceback (most recent call last)' not in log
            ckpt=load_completed(BASE,checkpoint_ref(row['parent_tag'],'base',7246),row['tokenizer'],8)
            assert ckpt.ledger==result['compute_ledger']
            stage=ckpt.ledger['stages'][-1]
            assert stage['step']==7246 and stage['tokens']==3798990848 and ckpt.ledger['train_flops']<3e18
            expected_data={alias:row['dataset_fingerprints'][source] for source,alias in row['aliases'].items()
                           if config['pretraining']['mixture'].get(alias,0)>0}
            assert stage['data']=={'pretrain':expected_data}
            assert ckpt.meta['user_config']['scheduling_mode']=='capped_crop_compensated'
            assert 'capped_buffered_tokens' in ckpt.meta['pretrain_exposure']['totals']
            payloads={}
            for file in ckpt.directory.iterdir():
                if file.suffix=='.pt':
                    with ZipFile(file) as archive:assert archive.testzip() is None,file
                    payloads[file.name]=sha256(file)
            assert len(payloads)==9
            record={'case':row['id'],'original_job':row['parent_job'],'original_slurm_state':'FAILED',
                    'reason':'post-verification shell ESTALE; no training rerun',
                    'recovery_job':os.environ['SLURM_JOB_ID'],'at':datetime.now().astimezone().isoformat(),
                    'checkpoint':ckpt.spec,'payload_sha256':payloads,'config_sha256':sha256(directory/'config.json'),
                    'result_sha256':sha256(directory/'results.json'),
                    'domain_loss_sources':config['evaluation']['loss_sources']}
            write_json(directory/'recovery-attestation.json',record);records.append(record)
            print('VERIFIED_PARENT',row['id'],flush=True)
        for row in failed:
            row['stage']='children';row['parent_recovery']='recovery-attestation.json'
            row['original_failure_reason']=row.pop('reason',None)
        state['status']='running_recovered_parents'
        state.pop('error',None)
        write_json(ROOT/'parent-recovery.json',{'records':records,'backup':str(backup)})
        write_json(path,state)
        print('RECOVERED',len(records),'parents; original FAILED job evidence preserved',flush=True)


if __name__=='__main__':main()
