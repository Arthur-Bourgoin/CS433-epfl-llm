"""Prepare a local official package and independent finalists; never upload."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from scripts.experiment_checkpoints import sha256
from nanochat.datapipe import read_manifest

ROOT=Path('/vast/alili/cs433-final-autonomous-20261217')
OUT=ROOT/'handoff-finalist'


def main():
    board=json.loads((ROOT/'leaderboards.json').read_text())['eligible']
    assert board[0]['trial']=='fp-o-a-60-q13-lr40-b256' and board[0]['step']==296
    OUT.mkdir(exist_ok=False)
    for i,row in enumerate(board[:2],1):
        src=Path(row['checkpoint_path']);dst=OUT/f'candidate-{i}';dst.mkdir()
        training=json.loads((ROOT/'runs'/row['output']/'training.json').read_text())
        ck=next(x for x in training['checkpoints'] if x['step']==row['step'])
        assert sha256(src)==ck['model_sha256'] and row['lineage_flops']<=3e18
        meta=src.with_name(f'meta_{row["step"]:06d}.json')
        assert sha256(meta)==ck['metadata_sha256']
        shutil.copyfile(src,dst/src.name);shutil.copyfile(meta,dst/meta.name)
        assert sha256(dst/src.name)==sha256(src)
        (dst/'provenance.json').write_text(json.dumps(row,indent=2)+'\n')
        shutil.copytree(row['metadata'],dst/'evaluation')
    winner=board[0]
    card={'team':'CS433-epfl-llm project team',
          'notes':'Selected on released official validation after extensive exploration. Pretraining from random initialization: d12 width768 context1024, 7246 updates, FineMath native score>=4.21875 60%, unfiltered CodeParrot40%. SFT 296 updates batch256 microbatch8, optimizer warm start, init_lr_frac0.4. No RL in selected lineage. Selection compute declared via manifests. Full from-scratch replay is not performed for this packaging; same recipe can vary across execution.',
          'sources':[]}
    meta=json.loads((OUT/'candidate-1/meta_000296.json').read_text())
    for stage in meta['compute_ledger']['stages']:
        for kind,aliases in stage['data'].items():
            for alias,fp in aliases.items():
                m=read_manifest(alias,kind);assert m and m['fingerprint']==fp
                card['sources'].append({'name':alias,'how_used':f'Catalog {kind} source; exact selection and counts in manifest. Text unchanged; official decontamination/split. Mixture in ledger and reproduction script.'})
    (OUT/'data_card_input.json').write_text(json.dumps(card,indent=2)+'\n')
    subprocess.run([sys.executable,'-m','scripts.make_submission','--model',winner['spec'],
       '--runner','runs/reproduce_autonomous_finalist.sh','--data-card',str(OUT/'data_card_input.json'),
       '--out',str(OUT/'package')],check=True)
    manifest=json.loads((OUT/'package/data_manifest.json').read_text());assert not manifest['problems']
    assert sha256(OUT/'package/policy/model_000296.pt')==sha256(Path(winner['checkpoint_path']))
    hashes={str(p.relative_to(OUT)):sha256(p) for p in OUT.rglob('*') if p.is_file()}
    (OUT/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('PACKAGE_READY',OUT/'package',flush=True)


if __name__=='__main__':main()
