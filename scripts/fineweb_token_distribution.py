"""Full-document FineWeb token_count weighted EDU distribution, unique texts."""
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

import pyarrow.parquet as pq

root = Path('/nfs/alili/CS433-fineweb-edu/results')
raw = Path('/nfs/alili/cs433-nanochat/raw/HuggingFaceFW--fineweb/sample-10BT/train')
lengths = {}
for i in range(15):
    name = f'{i:05d}.parquet'
    column = pq.read_table(raw / name, columns=['token_count']).column(0).combine_chunks()
    assert column.null_count == 0
    lengths[name] = column.to_numpy()
    assert (lengths[name] >= 0).all()
print('Loaded all token_count columns', flush=True)

rounded = Counter()
bins = Counter()
thresholds = Counter()
documents = 0
total_tokens = 0
weighted_sum = 0.0
for i in range(8):
    reports = [json.loads((root / f'{prefix}-part-{i}.json').read_text())
               for prefix in ['edu-joint8-p8', 'edu-remaining7-p8']]
    assert all(r['status'] == 'finished' for r in reports)
    with tempfile.TemporaryDirectory(prefix='edu-token-hist-') as tmp:
        first, second = [Path(tmp) / name for name in ['first.sqlite', 'second.sqlite']]
        shutil.copyfile(f'/vast/alili/cs433-edu/joint8-p8/part-{i}.sqlite', first)
        shutil.copyfile(f'/vast/alili/cs433-edu/remaining7-p8/part-{i}.sqlite', second)
        db = sqlite3.connect(first)
        db.execute('ATTACH DATABASE ? AS extra', (str(second),))
        for schema, report in zip(['main', 'extra'], reports):
            assert db.execute(f'SELECT count(*) FROM {schema}.scores').fetchone()[0] == report['documents_scored']
        query = '''SELECT score,int_score,shard,row_index FROM main.scores UNION ALL
                   SELECT score,int_score,shard,row_index FROM extra.scores AS e
                   WHERE NOT EXISTS (SELECT 1 FROM main.scores AS m WHERE m.hash=e.hash)'''
        for score, integer, shard, row_index in db.execute(query):
            assert math.isfinite(score) and 0 <= row_index < len(lengths[shard])
            tokens = int(lengths[shard][row_index])
            rounded[integer] += tokens
            bins[math.floor(score * 4)] += tokens
            for threshold in range(6):
                if score >= threshold:
                    thresholds[threshold] += tokens
            documents += 1
            total_tokens += tokens
            weighted_sum += score * tokens
        db.close()
    print('partition', i, 'complete', flush=True)

assert documents == 14817470
assert sum(rounded.values()) == sum(bins.values()) == total_tokens
result = {
    'documents': documents, 'total_tokens': total_tokens,
    'weighting': 'Original FineWeb token_count, full document without cap; not nanochat or classifier tokenization',
    'deduplication': 'content SHA256; original joint8 occurrence retained for cross-group duplicates',
    'token_weighted_mean_score': weighted_sum / total_tokens,
    'rounded_distribution': [{'score': i, 'tokens': rounded[i], 'percent': 100 * rounded[i] / total_tokens} for i in range(6)],
    'raw_bins': [{'lower_inclusive': i / 4, 'upper_exclusive': (i+1) / 4,
                  'tokens': bins[i], 'percent': 100 * bins[i] / total_tokens}
                 for i in range(min(bins), max(bins) + 1)],
    'retention': [{'threshold': i, 'rounded_tokens': sum(v for k,v in rounded.items() if k >= i),
                   'rounded_percent': 100 * sum(v for k,v in rounded.items() if k >= i) / total_tokens,
                   'raw_tokens': thresholds[i], 'raw_percent': 100 * thresholds[i] / total_tokens}
                  for i in range(6)]
}
(root / 'fineweb15-token-distribution.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
