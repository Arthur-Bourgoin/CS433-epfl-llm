"""Rebuild exact finalist catalog specs, including native FineMath selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import pyarrow.parquet as pq
import overnight_filters
from scripts.prepare_data import build_config, pretrain_parts


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args();sources=json.loads(args.manifest.read_text())['sources']
    config={'pretrain':{},'sft':{}}
    for m in sources:config[m['kind']][m['name']]=m['spec']
    for alias,spec in config['pretrain'].items():
        if spec.get('filter')=='overnight_filters:selected':
            assert spec['registry']=='finemath' and spec['notes']['filter_provenance']['raw_threshold']==4.21875
            pretrain_parts(alias,{'registry':'finemath','num_shards':64},8)
            raw=Path(os.environ['NANOCHAT_BASE_DIR'])/'raw/HuggingFaceTB--finemath/finemath-4plus/train'
            decisions={}
            for p in sorted(raw.glob('*.parquet'))[:64]:
                for b in pq.ParquetFile(p).iter_batches(batch_size=4096,columns=['text','score']):
                    for r in b.to_pylist():decisions.setdefault(hashlib.sha256(r['text'].encode()).digest(),r['score']>=4.21875)
            overnight_filters.DECISIONS=decisions
    built=build_config(config,num_workers=8)
    for m in sources:assert built[m['kind'],m['name']]['fingerprint']==m['fingerprint'],m['name']
    print('Exact prepared dataset fingerprints verified')


if __name__=='__main__':main()
