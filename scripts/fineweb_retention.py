import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from collections import Counter

root = Path('/nfs/alili/CS433-fineweb-edu/results')
reports = []
for prefix in ['edu-joint8-p8', 'edu-remaining7-p8']:
    for i in range(8):
        r = json.loads((root / f'{prefix}-part-{i}.json').read_text())
        assert r['status'] == 'finished', (prefix, i, r['status'])
        reports.append(r)

hist = Counter()
raw = Counter()
duplicates = 0
for i in range(8):
    with tempfile.TemporaryDirectory(prefix='edu-retention-') as tmp:
        first, second = [Path(tmp) / name for name in ['first.sqlite', 'second.sqlite']]
        shutil.copyfile(f'/vast/alili/cs433-edu/joint8-p8/part-{i}.sqlite', first)
        shutil.copyfile(f'/vast/alili/cs433-edu/remaining7-p8/part-{i}.sqlite', second)
        db = sqlite3.connect(first)
        db.execute('ATTACH DATABASE ? AS extra', (str(second),))
        assert db.execute('SELECT count(*) FROM main.scores').fetchone()[0] == reports[i]['documents_scored']
        assert db.execute('SELECT count(*) FROM extra.scores').fetchone()[0] == reports[8+i]['documents_scored']
        query = '''SELECT score,int_score FROM main.scores UNION ALL
                   SELECT score,int_score FROM extra.scores AS e
                   WHERE NOT EXISTS (SELECT 1 FROM main.scores AS m WHERE m.hash=e.hash)'''
        count = 0
        for score, integer in db.execute(query):
            hist[integer] += 1
            for threshold in range(6):
                raw[threshold] += score >= threshold
            count += 1
        duplicates += reports[i]['documents_scored'] + reports[8+i]['documents_scored'] - count
        db.close()
        print('partition', i, 'unique', count, flush=True)
n = sum(hist.values())
result = {'unique_documents': n, 'cross_group_duplicates': duplicates,
          'duplicate_policy': 'Keep original joint8 score when a text hash occurs in both groups',
          'histogram': dict(sorted(hist.items())),
          'retention': [{'threshold': t, 'rounded_count': sum(v for k,v in hist.items() if k >= t),
                         'rounded_percent': 100*sum(v for k,v in hist.items() if k >= t)/n,
                         'raw_count': raw[t], 'raw_percent': 100*raw[t]/n} for t in range(6)]}
(root / 'fineweb15-retention.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
