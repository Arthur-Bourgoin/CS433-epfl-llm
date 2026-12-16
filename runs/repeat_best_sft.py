"""Prepare one exact SFT replication of the retained best final recipe."""
import copy
import json
from pathlib import Path
from runs.final_campaign import BASE, ROOT, validate_environment
from scripts.experiment_checkpoints import load_completed, sha256
from scripts.run_experiment import plan, write_json


def main():
    design=json.loads((ROOT/'design.json').read_text())
    validate_environment(design)
    original='final-fm25-0-90-10-s16'
    tag='final-fm25-0-90-10-s16-confirm01'
    config=json.loads((ROOT/'executions'/original/'config.json').read_text())
    parent=load_completed(BASE,config['checkpoint'],design['tokenizer'],8)
    old=copy.deepcopy(config)
    config.update(experiment_id=tag,output_tag=tag)
    assert {k:v for k,v in config.items() if k not in ['experiment_id','output_tag']}=={
        k:v for k,v in old.items() if k not in ['experiment_id','output_tag']}
    resolved=plan(copy.deepcopy(config),parent)
    assert resolved['planned_compute']['total_flops']<=3e18
    target=ROOT/'confirmations'/tag
    target.mkdir(parents=True,exist_ok=False)
    task=copy.deepcopy(next(r for r in design['tasks'] if r['tag']==original))
    task.update(tag=tag,status='ready',category='explicit_confirmation',repeat_of=original)
    write_json(target/'config.json',config)
    write_json(target/'task.json',task)
    write_json(target/'confirmation.json',{'original':original,'parent':config['checkpoint'],
        'parent_metadata_sha256':parent.metadata_sha256,'original_config_sha256':sha256(ROOT/'executions'/original/'config.json'),
        'seed':config['seed'],'planned_compute':resolved['planned_compute'],
        'interpretation':'Same-parent same-seed SFT execution repeat, not independent pretraining or seed variation'})
    print(target,flush=True)


if __name__=='__main__':main()
