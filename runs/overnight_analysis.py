"""One-off official-token capacity analysis; no training or synthetic data."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.tokenizer import RustBPETokenizer
from mixture_optimization.campaign_inputs import prepared_manifest, tokenizer_fingerprints
from scripts.experiment_checkpoints import sha256

BASE = Path('/vast/alili/cs433-stage1/data')
ROOT = Path('/vast/alili/cs433-overnight-20261215')
T = 3798990848
ALIASES = {'fineweb': 'fineweb_edu2_joint15', 'finemath': 'finemath_joint64', 'codeparrot': 'codeparrot_joint10'}
RAW = {'fineweb': 'HuggingFaceFW--fineweb/sample-10BT', 'finemath': 'HuggingFaceTB--finemath/finemath-4plus', 'codeparrot': 'codeparrot--codeparrot-clean/default'}


def protect():
    campaign = Path('/vast/alili/cs433-stage1-filtered/production')
    obs = json.loads((campaign / 'observations.json').read_text())
    best = max(obs['observations'], key=lambda r: r['scores_pp']['overall'])
    target = ROOT / 'protected'
    target.mkdir(exist_ok=True)
    assert best['lineage_compute']['within_training_budget']
    assert best['lineage_compute']['total_training_flops'] <= 3e18
    checksums = {}
    for label, src in [('sft', Path(best['checkpoint']).parent),
                       ('parent', BASE / 'base_checkpoints' / best['parent_attempt_id']),
                       ('tokenizer', BASE / 'tokenizer'),
                       ('evaluation', campaign / best['scoring_attempt_id'])]:
        dst = target / label
        dst.mkdir(exist_ok=True)
        for path in src.iterdir():
            if not path.is_file() or (label == 'evaluation' and path.name not in ['evaluation.json', 'outputs.jsonl', 'results.json', 'config.json']):
                continue
            copied = dst / path.name
            if not copied.exists():
                shutil.copyfile(path, copied)
            assert sha256(copied) == sha256(path)
            checksums[str(copied.relative_to(target))] = sha256(copied)
    assert len(list((target / 'parent').glob('optim_*rank*.pt'))) == 8
    (target / 'candidate.json').write_text(json.dumps(best, indent=2) + '\n')
    (target / 'SHA256SUMS.json').write_text(json.dumps(checksums, indent=2) + '\n')
    print('PROTECTED', best['logical_experiment_id'], best['scores_pp'], flush=True)


def analyze(source, threads):
    out = ROOT / 'analysis' / source
    out.mkdir(parents=True, exist_ok=True)
    metadata = {'source': source, 'alias': ALIASES[source], 'tokenizer': tokenizer_fingerprints(BASE),
                'cap': 1025, 'T': T, 'convention': 'official BOS-inclusive length; capped=min(length,1025); prepared reference train only',
                'rank_convention': 'reference prepared row-group rank; filtered rebuild can redistribute, exact capacities measured separately',
                'inputs': [], 'scores': []}
    raw = sorted((BASE / 'raw' / RAW[source] / 'train').glob('*.parquet'))
    expected_shards = {'fineweb':15,'finemath':64,'codeparrot':10}[source]
    assert len(raw) == expected_shards
    with tempfile.TemporaryDirectory(prefix='overnight-analysis-') as tmp:
        db = sqlite3.connect(Path(tmp) / 'scores.sqlite')
        db.execute('CREATE TABLE scores(hash BLOB PRIMARY KEY,score REAL NOT NULL) WITHOUT ROWID')
        if source == 'finemath':
            native = Counter()
            minimum, maximum = math.inf, -math.inf
            for path in raw:
                pf = pq.ParquetFile(path)
                assert {'text', 'score', 'int_score'} <= set(pf.schema.names)
                for batch in pf.iter_batches(batch_size=4096, columns=['text','score','int_score']):
                    rows = batch.to_pylist()
                    assert all(r['score'] is not None and math.isfinite(r['score']) for r in rows)
                    native.update(str(r['int_score']) for r in rows)
                    minimum = min(minimum, min(r['score'] for r in rows)); maximum = max(maximum, max(r['score'] for r in rows))
                    db.executemany('INSERT OR IGNORE INTO scores VALUES (?,?)',
                        [(hashlib.sha256(r['text'].encode()).digest(),r['score']) for r in rows])
                db.commit()
                metadata['inputs'].append({'path':str(path),'sha256':sha256(path),'rows':pf.metadata.num_rows})
                print('INDEXED',path.name,flush=True)
            metadata['native_metadata'] = {'field':'score','observed_min':minimum,'observed_max':maximum,'int_score_counts':dict(native)}
        else:
            groups = ['joint8-p8','remaining7-p8'] if source == 'fineweb' else ['codeparrot10-p8']
            matched = {}
            for group in groups:
                for i in range(8):
                    path = Path('/vast/alili/cs433-edu') / group / f'part-{i}.sqlite'
                    local = Path(tmp) / 'input.sqlite'; shutil.copyfile(path,local)
                    archive = sqlite3.connect(local.as_uri()+'?mode=ro&immutable=1',uri=True)
                    assert archive.execute('PRAGMA quick_check').fetchall()==[('ok',)]
                    identity=json.loads(archive.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
                    assert identity['partition']==i and identity['partitions']==8
                    repo = 'HuggingFaceFW/fineweb-edu-classifier' if source=='fineweb' else 'HuggingFaceTB/stack-edu-classifier-python'
                    revision = '284663cbb2dabf9bda30d8f8cc49601251ee1631' if source=='fineweb' else '2b36efbd7a00b5db416d7550c5ad42b561355517'
                    assert identity['repo']==repo and identity['revision']==revision
                    for shard in identity['raw_shards']:
                        if shard['name'] not in matched:
                            p=BASE/'raw'/RAW[source]/'train'/shard['name']; assert sha256(p)==shard['sha256']; matched[p.name]=shard
                    db.executemany('INSERT OR IGNORE INTO scores VALUES (?,?)',
                                   ((bytes.fromhex(k),s) for k,s in archive.execute('SELECT hash,score FROM scores')))
                    db.commit(); archive.close()
                    metadata['scores'].append({'path':str(path),'sha256':sha256(local),'identity':identity})
            assert len(matched)==expected_shards
            metadata['inputs']=list(matched.values())
        directory, manifest, files, outputs = prepared_manifest(BASE,ALIASES[source],'pretrain')
        metadata['prepared_fingerprint']=manifest['fingerprint']
        tokenizer=RustBPETokenizer.from_directory(str(BASE/'tokenizer'))
        schema=pa.schema([('hash',pa.binary(32)),('score',pa.float64()),('length',pa.int64()),('rank',pa.int8()),('part',pa.string())])
        cache=out/'records.parquet'; partial=out/'records.parquet.tmp'
        with pq.ParquetWriter(partial,schema,compression='zstd') as writer:
            for rel, expected in outputs.items():
                pf=pq.ParquetFile(directory/rel); content=hashlib.sha256()
                for group in range(pf.num_row_groups):
                    offset=0
                    for batch in pf.iter_batches(batch_size=512,row_groups=[group],columns=['text']):
                        texts=batch.column(0).to_pylist()
                        for text in texts:content.update(text.encode()+b'\0')
                        if not rel.startswith('train/'):continue
                        hashes=[hashlib.sha256(t.encode()).digest() for t in texts]
                        scores=[]
                        for key in hashes:
                            row=db.execute('SELECT score FROM scores WHERE hash=?',(key,)).fetchone()
                            assert row is not None, ('missing score',source,key.hex())
                            scores.append(row[0])
                        ids=tokenizer.encode(texts,prepend=tokenizer.get_bos_token_id(),num_threads=threads)
                        ranks=[group%8 if pf.num_row_groups>=8 else (offset+j)%8 for j in range(len(texts))]
                        writer.write_table(pa.Table.from_pydict({'hash':hashes,'score':scores,'length':[len(x) for x in ids],
                            'rank':ranks,'part':[rel]*len(texts)},schema=schema))
                        offset+=len(texts)
                assert content.hexdigest()==expected
                print('TOKENIZED',rel,flush=True)
        partial.replace(cache);db.close()
    table=pq.read_table(cache,columns=['score','length','rank','part'])
    scores=table['score'].to_numpy(); lengths=table['length'].to_numpy(); ranks=table['rank'].to_numpy(); capped=np.minimum(lengths,1025)
    assert len(scores)==manifest['counts']['train']
    old=json.loads(Path('/vast/alili/cs433-stage1-filtered/production/capacity.json').read_text())['sources'][ALIASES[source]]
    assert int(lengths.sum())==old['tokens'] and int(capped.sum())==old['capped_tokens']
    thresholds=[2,2.25,2.5,2.75,3,3.25,3.5] if source=='fineweb' else [None,1.5,1.75,2,2.25,2.5,2.75,3]
    ordered=np.argsort(scores,kind='stable')[::-1]; cumulative=np.cumsum(capped[ordered]); total=int(capped.sum())
    def threshold_for_mass(mass):
        if mass>total:return None
        return float(scores[ordered[min(int(np.searchsorted(cumulative,mass)),len(scores)-1)]])
    if source=='finemath':thresholds=[None]+[threshold_for_mass(total*r) for r in [.9,.75,.5,.25]]
    shares={'fineweb':[.05,.1,.2],'finemath':[.6,.8,.9,.95,1.0],'codeparrot':[.1,.2,.4]}[source]
    retention=[]
    for threshold in thresholds:
        keep=np.ones(len(scores),dtype=bool) if threshold is None else scores>=threshold
        m=int(capped[keep].sum());rank=[int(capped[keep&(ranks==i)].sum()) for i in range(8)]
        retention.append({'threshold':threshold,'documents':int(keep.sum()),'tokens':int(lengths[keep].sum()),'capped_tokens':m,
          'capped_retention':m/total,'rank_capped_tokens_reference_layout':rank,'worst_rank_usable_proxy':8*min(rank),
          'exposure':[{'share':p,'nominal_lower_bound':p*T/m if m else None,'worst_rank_lower_bound':p*T/(8*min(rank)) if min(rank) else None} for p in shares]})
    metadata.update(records_sha256=sha256(cache),reference_documents=len(scores),reference_tokens=int(lengths.sum()),reference_capped_tokens=total,
        length_quantiles={str(q):float(np.quantile(lengths,q)) for q in [.0,.25,.5,.75,.9,.95,.99,1.]},
        score_quantiles={str(q):float(np.quantile(scores,q)) for q in [.0,.25,.5,.75,.9,.95,.99,1.]},
        thresholds=retention,capacity_matched_thresholds=[{'share':p,'headroom':h,'target':p*T*h,'threshold':threshold_for_mass(p*T*h)} for p in shares for h in [1.,1.15]])
    edges=np.arange(math.floor(scores.min()*4)/4,math.ceil(scores.max()*4)/4+.5,.25)
    metadata['histogram']=[{'lower':float(edges[i]),'upper':float(edges[i+1]),'documents':int(n),'tokens':int(a),'capped_tokens':int(b)}
      for i,(n,a,b) in enumerate(zip(np.histogram(scores,edges)[0],np.histogram(scores,edges,weights=lengths)[0],np.histogram(scores,edges,weights=capped)[0]))]
    (out/'report.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'source':source,'thresholds':retention},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',choices=[*ALIASES,'protect']);parser.add_argument('--threads',type=int,default=16)
    args=parser.parse_args()
    protect() if args.source=='protect' else analyze(args.source,args.threads)
