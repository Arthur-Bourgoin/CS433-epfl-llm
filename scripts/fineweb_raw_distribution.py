"""Histogram of unrounded FineWeb-Edu scores, deduplicated across both runs."""
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sqlite3
import tempfile

root = Path('/nfs/alili/CS433-fineweb-edu/results')
reports = {}
for prefix in ['edu-joint8-p8', 'edu-remaining7-p8']:
    for i in range(8):
        report = json.loads((root / f'{prefix}-part-{i}.json').read_text())
        assert report['status'] == 'finished'
        reports[prefix, i] = report

histogram = Counter()
total = 0
score_sum = 0.0
minimum, maximum = math.inf, -math.inf
for i in range(8):
    with tempfile.TemporaryDirectory(prefix='edu-raw-hist-') as tmp:
        first, second = [Path(tmp) / name for name in ['first.sqlite', 'second.sqlite']]
        shutil.copyfile(f'/vast/alili/cs433-edu/joint8-p8/part-{i}.sqlite', first)
        shutil.copyfile(f'/vast/alili/cs433-edu/remaining7-p8/part-{i}.sqlite', second)
        db = sqlite3.connect(first)
        db.execute('ATTACH DATABASE ? AS extra', (str(second),))
        for schema, prefix in [('main', 'edu-joint8-p8'), ('extra', 'edu-remaining7-p8')]:
            assert db.execute(f'SELECT count(*) FROM {schema}.scores').fetchone()[0] == reports[prefix, i]['documents_scored']
        query = '''SELECT score FROM main.scores UNION ALL
                   SELECT score FROM extra.scores AS e
                   WHERE NOT EXISTS (SELECT 1 FROM main.scores AS m WHERE m.hash=e.hash)'''
        for (score,) in db.execute(query):
            assert math.isfinite(score)
            histogram[math.floor(score * 4)] += 1
            total += 1
            score_sum += score
            minimum = min(minimum, score)
            maximum = max(maximum, score)
        db.close()
        print('partition', i, 'complete', flush=True)

assert total == 14817470
result = {
    'documents': total, 'bin_width': 0.25, 'mean': score_sum / total,
    'min': minimum, 'max': maximum,
    'deduplication': 'content SHA256; original joint8 score retained for cross-group duplicates',
    'bins': [{'lower_inclusive': i / 4, 'upper_exclusive': (i + 1) / 4,
              'count': histogram[i], 'percent': 100 * histogram[i] / total}
             for i in range(min(histogram), max(histogram) + 1)]
}
output = root / 'fineweb15-raw-distribution.json'
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
