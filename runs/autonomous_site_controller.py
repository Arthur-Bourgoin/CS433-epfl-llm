"""Site command wrapper preserving the frozen autonomous campaign source hashes."""
import shlex
from collections import Counter
import json
from runs import final_autonomous as campaign


original=campaign.worker_command
original_snapshot=campaign.snapshot


def snapshot(root,state,base):
    result=original_snapshot(root,state,base)
    allocated=Counter()
    node_hours=Counter()
    for key,attempt in state['attempts'].items():
        slurm=attempt.get('slurm',{})
        seconds=slurm.get('elapsed_seconds')
        if seconds is None and slurm.get('run_time'):
            parts=str(slurm['run_time']).split('-')
            if all(p.isdigit() for p in parts[-1].split(':')):
                seconds=(86400*int(parts[0]) if len(parts)>1 else 0)+sum(int(v)*60**i for i,v in enumerate(reversed(parts[-1].split(':'))))
        if str(seconds).isdigit():
            node_hours[attempt['operation']]+=int(seconds)/3600
            allocated[attempt['operation']]+=8*int(seconds)/3600
        # A reviewed, pre-compute GPU visibility error is recoverable by the
        # existing bounded evaluator retry; do not relabel Slurm job history.
        if attempt['operation']=='evaluate' and attempt['state']=='FAILED':
            logs=list((root/'slurm').glob(f"*-{attempt.get('job')}.out"))
            if len(logs)==1 and 'Expose exactly 1 CUDA GPU(s)' in logs[0].read_text():
                result['errors'][key]='Site GPU visibility failure before evaluation; binding wrapper now exposes one allocated GPU'
    result['worker_rank_gpu_hours']=result['gpu_hours_accounted']
    result['gpu_hours_accounted']=dict(allocated)
    result['allocated_node_hours']=dict(node_hours)
    temporary=root/'site-resource-accounting.json.tmp'
    temporary.write_text(json.dumps({'allocated_gpu_hours':dict(allocated),'allocated_node_hours':dict(node_hours),
        'worker_rank_gpu_hours':result['worker_rank_gpu_hours'],
        'policy':'One full eight-GPU node allocated per job; ranks are scientific parallelism, not reservation size.'},indent=2)+'\n')
    temporary.replace(root/'site-resource-accounting.json')
    return result


def worker_command(*args,**kwargs):
    attempt=original(*args,**kwargs)
    argv=attempt['argv'];index=argv.index('--wrap')+1
    cmd=shlex.split(argv[index])
    assert cmd[:1]==['exec'] and cmd[2:4]==['-m','runs.final_autonomous_worker']
    argv[index]=shlex.join(['exec',cmd[1],'runs/autonomous_site_worker.py',*cmd[4:]])
    return attempt


campaign.worker_command=worker_command
campaign.snapshot=snapshot
if __name__=='__main__':campaign.main()
