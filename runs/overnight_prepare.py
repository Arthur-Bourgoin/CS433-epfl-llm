"""Prepare one immutable score variant through the official catalog pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import pyarrow.parquet as pq
import overnight_filters
from mixture_optimization.campaign_inputs import measure_capacity
from scripts.experiment_checkpoints import sha256
from scripts.prepare_data import build_config

ROOT=Path('/vast/alili/cs433-overnight-20261215')
BASE=Path('/vast/alili/cs433-stage1/data')


def main(source,label):
    report=json.loads((ROOT/'analysis'/source/'report.json').read_text())
    if source=='finemath':
        fraction=int(label)/100
        index={.9:1,.75:2,.5:3,.25:4}[fraction]
        threshold=report['thresholds'][index]['threshold']
    else:threshold=float(label)
    alias=f'overnight_{source}_{label.replace(".","p")}'
    paths=ROOT/'prepared';paths.mkdir(exist_ok=True)
    decisions={};snapshots={};cost=0
    if source=='finemath':
        for info in report['inputs']:
            path=Path(info['path']);assert sha256(path)==info['sha256']
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=['text','score']):
                for r in batch.to_pylist():decisions.setdefault(hashlib.sha256(r['text'].encode()).digest(),r['score']>=threshold)
    else:
        for item in report['scores']:
            path=Path(item['path']);assert sha256(path)==item['sha256']
            with sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
                identity=json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0]);assert identity==item['identity']
                for key,score in db.execute('SELECT hash,score FROM scores'):decisions.setdefault(bytes.fromhex(key),score>=threshold)
            snapshots[str(path)]=item['sha256']
        for info in report['inputs']:
            raw={'fineweb':'HuggingFaceFW--fineweb/sample-10BT','codeparrot':'codeparrot--codeparrot-clean/default'}[source]
            assert sha256(BASE/'raw'/raw/'train'/info['name'])==info['sha256']
        if source=='fineweb':cost=1156178986715775614
        else:
            r=Path('/nfs/alili/CS433-stack-edu/results')
            cost=sum(json.loads(p.read_text())['data_flops'] for p in r.glob('stack-edu-codeparrot10-p8-part-*.json'))
            assert cost>0
    spec={'registry':source,'num_shards':{'fineweb':15,'finemath':64,'codeparrot':10}[source],
          'filter':'overnight_filters:selected','data_flops':cost,'notes':{'filter_provenance':{
          'raw_threshold':threshold,'implementation_sha256':sha256(Path('overnight_filters.py')),
          'dependencies':{'runs/overnight_prepare.py':sha256(Path('runs/overnight_prepare.py'))}},
          'score_snapshot_hashes':snapshots,'analysis_report_sha256':sha256(ROOT/'analysis'/source/'report.json'),
          'score_origin':'native FineMath score (no extra classifier inference)' if source=='finemath' else 'archived classifier raw regression',
          'requested_retention_label':label}}
    existing=BASE/'data'/alias/'manifest.json'
    if existing.exists():assert json.loads(existing.read_text())['spec']==spec,'Use a fresh alias for changed provenance'
    overnight_filters.DECISIONS=decisions
    manifest=build_config({'pretrain':{alias:spec}},num_workers=8)['pretrain',alias]
    overnight_filters.DECISIONS=None
    capacity=measure_capacity(BASE,[alias],threads=16,context=1024)
    record={'alias':alias,'source':source,'label':label,'threshold':threshold,'spec':spec,'manifest':manifest,'capacity':capacity}
    (paths/f'{alias}.json').write_text(json.dumps(record,indent=2)+'\n')
    print('PREPARED',alias,manifest['fingerprint'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('label');a=parser.parse_args();main(a.source,a.label)
