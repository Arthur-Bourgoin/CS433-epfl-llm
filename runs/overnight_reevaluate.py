"""Reevaluate a retained checkpoint exactly, without changing training data."""
import copy
import json
from pathlib import Path
import sys
from mixture_optimization.campaign import Campaign,runner_config,checkpoint_ref
from scripts.run_experiment import write_json,run_experiment
from filelock import FileLock
from scripts.experiment_checkpoints import load_completed
from scripts.run_experiment import checkpoint_tag_lock

ROOT=Path('/vast/alili/cs433-overnight-20261215')
PROD=Path('/vast/alili/cs433-stage1-filtered/production')
BASE=Path('/vast/alili/cs433-stage1/data')


def main(tag):
    c=Campaign(PROD);obs=json.loads((PROD/'observations.json').read_text())['observations']
    row=next(r for r in obs if r['attempt_id']==tag)
    # Refuse a missing/pruned payload; no retraining is substituted for an
    # exact-checkpoint diagnostic.
    load_completed(BASE,checkpoint_ref(tag,'sft',148),c.state['freeze']['tokenizer'])
    directory=ROOT/'reevaluations'/tag;directory.mkdir(parents=True,exist_ok=True)
    config=runner_config(c.manifest['recipe'],c.settings,{},'eval','overnight-check-'+tag[-24:],training_attempt=tag)
    write_json(directory/'config.json',config)
    run_experiment(directory/'config.json',BASE)
    original=[json.loads(line) for line in (PROD/row['scoring_attempt_id']/'outputs.jsonl').open()]
    repeated=[json.loads(line) for line in (directory/'outputs.jsonl').open()]
    a={r['id']:r for r in original};b={r['id']:r for r in repeated};assert len(a)==len(b)==638 and a.keys()==b.keys()
    report={'checkpoint':tag,'identical_correctness':all(a[k]['correct']==b[k]['correct'] for k in a),
        'identical_outputs':all(a[k]['output']==b[k]['output'] for k in a),
        'changed_correctness':[k for k in a if a[k]['correct']!=b[k]['correct']],
        'changed_extraction':[k for k in a if a[k].get('extracted')!=b[k].get('extracted')],
        'scores':json.loads((directory/'results.json').read_text())['benchmarks']}
    write_json(directory/'comparison.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main(sys.argv[1])
