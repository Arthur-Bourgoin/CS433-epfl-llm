"""Read-only audit export of all autonomous train/eval receipts, including errors."""
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
from scripts.experiment_checkpoints import sha256

ROOT=Path('/vast/alili/cs433-final-autonomous-20261217')


def main():
    state=json.loads((ROOT/'state.json').read_text());attempts=[]
    for key,a in state['attempts'].items():
        directory=ROOT/'runs'/a['output']
        if a['operation']=='evaluate':directory/=f"eval-{a['step']:06d}"+(f"-attempt-{a['ordinal']}" if a['ordinal']>1 else '')
        artifacts={}
        for name in (['training.json'] if a['operation']=='train' else ['result.json','evaluation.json']):
            p=directory/name
            if p.exists():artifacts[name]=json.loads(p.read_text())
        evidence={}
        for name in ['training.json','result.json','evaluation.json','outputs.jsonl']:
            p=directory/name
            if p.is_file():evidence[name]={'sha256':sha256(p),'bytes':p.stat().st_size,'cluster_path':str(p)}
        attempts.append({'key':key,'attempt':a,'artifacts':artifacts,'evidence':evidence})
    result={'captured_at':datetime.now(timezone.utc).isoformat(),'state_sha256':sha256(ROOT/'state.json'),
        'counts':dict(Counter(a['attempt']['operation']+':'+a['attempt']['state'] for a in attempts)),
        'attempts':attempts,'note':'Full logs, weights and per-question outputs retained on cluster. These records preserve failures and budget eligibility without substituting scores.'}
    (ROOT/'archive-attempts.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['counts'],flush=True)


if __name__=='__main__':main()
