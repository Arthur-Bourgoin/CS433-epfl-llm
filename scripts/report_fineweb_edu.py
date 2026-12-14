"""Validate archived FineWeb distributions and produce Markdown and CSV tables."""
import csv
import json
from pathlib import Path


def main():
    root = Path('results/fineweb_edu')
    load = lambda name: json.loads((root / name).read_text())
    docs = load('fineweb15-raw-distribution.json')
    tokens = load('fineweb15-token-distribution.json')
    retention = load('fineweb15-retention.json')
    reports = [json.loads(p.read_text()) for p in sorted((root / 'partitions').glob('*.json'))]
    assert len(reports) == 16 and all(r['status'] == 'finished' for r in reports)
    n = docs['documents']
    mass = tokens['total_tokens']
    assert n == tokens['documents'] == retention['unique_documents'] == 14817470
    assert sum(r['documents_scored'] for r in reports) - retention['cross_group_duplicates'] == n
    assert sum(r['count'] for r in docs['bins']) == sum(retention['histogram'].values()) == n
    assert sum(r['tokens'] for r in tokens['raw_bins']) == sum(r['tokens'] for r in tokens['rounded_distribution']) == mass
    raw = []
    for d, t in zip(docs['bins'], tokens['raw_bins'], strict=True):
        assert (d['lower_inclusive'], d['upper_exclusive']) == (t['lower_inclusive'], t['upper_exclusive'])
        raw.append({'lower_inclusive': d['lower_inclusive'], 'upper_exclusive': d['upper_exclusive'],
                    'documents': d['count'], 'document_percent': d['percent'],
                    'tokens': t['tokens'], 'token_percent': t['percent']})
    rounded = []
    for row in tokens['rounded_distribution']:
        count = retention['histogram'][str(row['score'])]
        rounded.append({'score': row['score'], 'documents': count, 'document_percent': 100*count/n,
                        'tokens': row['tokens'], 'token_percent': row['percent']})
    thresholds = []
    for d, t in zip(retention['retention'], tokens['retention'], strict=True):
        threshold = d['threshold']
        assert threshold == t['threshold']
        assert d['rounded_count'] == sum(r['documents'] for r in rounded if r['score'] >= threshold)
        assert t['rounded_tokens'] == sum(r['tokens'] for r in rounded if r['score'] >= threshold)
        assert d['raw_count'] == sum(r['documents'] for r in raw if r['lower_inclusive'] >= threshold)
        assert t['raw_tokens'] == sum(r['tokens'] for r in raw if r['lower_inclusive'] >= threshold)
        thresholds.append({**d, **{k: v for k, v in t.items() if k != 'threshold' and not k.endswith('percent')},
                           'rounded_token_percent': t['rounded_percent'], 'raw_token_percent': t['raw_percent']})
    for name, rows in [('raw_distribution', raw), ('rounded_distribution', rounded), ('retention', thresholds)]:
        with (root / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# FineWeb-Edu — final distributions for all 15 shards', '',
             f'**{n:,} unique texts · {mass:,} full-document tokens.**', '',
             'Model: `HuggingFaceFW/fineweb-edu-classifier`, revision `284663cbb2dabf9bda30d8f8cc49601251ee1631`.',
             'Jobs `218895` (shards 0–7) and `218899` (shards 8–14) finished; all 16 final worker reports are archived in `partitions/`.', '',
             '## Counting conventions', '',
             '- Deduplicate exact text SHA256 hashes across all shards. For the 25,773 hashes shared by both runs, retain the original eight-shard score and occurrence.',
             '- Token weights are the original FineWeb `token_count` of the complete document, without a cap. They are neither nanochat tokens nor the classifier’s truncated 512-token input lengths.',
             '- Scores are raw regression outputs, not probabilities. Rounded scores use `int(round(max(0,min(score,5))))` (Python nearest-even).',
             '- These are raw-corpus statistics before catalog preparation, decontamination and train/validation splitting.', '',
             '## Rounded-score distribution', '',
             '| Score | Documents | Document share | Tokens | Token share |', '|---:|---:|---:|---:|---:|']
    lines += [f"| {r['score']} | {r['documents']:,} | {r['document_percent']:.4f}% | {r['tokens']:,} | {r['token_percent']:.4f}% |" for r in rounded]
    lines += ['', '## Raw-score distribution (bin width 0.25)', '',
              f"Document-weighted mean: **{docs['mean']:.4f}**. Token-weighted mean: **{tokens['token_weighted_mean_score']:.4f}**.",
              f"Observed range: [{docs['min']:.6f}, {docs['max']:.6f}].", '',
              '| Interval [lower, upper) | Documents | Document share | Tokens | Token share |', '|---|---:|---:|---:|---:|']
    lines += [f"| [{r['lower_inclusive']:g}, {r['upper_exclusive']:g}) | {r['documents']:,} | {r['document_percent']:.6f}% | {r['tokens']:,} | {r['token_percent']:.6f}% |" for r in raw]
    for convention in ['raw', 'rounded']:
        lines += ['', f'## Retention: {convention} score ≥ threshold', '',
                  '| Threshold | Documents retained | Document retention | Tokens retained | Token retention |', '|---:|---:|---:|---:|---:|']
        lines += [f"| ≥ {r['threshold']} | {r[convention+'_count']:,} | {r[convention+'_percent']:.6f}% | {r[convention+'_tokens']:,} | {r[convention+'_token_percent']:.6f}% |" for r in thresholds]
    lines += ['', '## Reproduction', '',
              'On the cluster, from `/nfs/alili/CS433-fineweb-edu`, using the classifier Python environment:', '',
              '```bash', 'python scripts/fineweb_retention.py', 'python scripts/fineweb_raw_distribution.py',
              'python scripts/fineweb_token_distribution.py', '```', '',
              'These scripts read completed SQLite snapshots from `/vast/alili/cs433-edu/{joint8-p8,remaining7-p8}/` and raw parquets for token counts. They copy SQLite databases to local temporary storage and write JSON to the cluster results directory.',
              'Archive the three generated `fineweb15-*.json` distributions here, then regenerate the tables locally:', '',
              '```bash', 'python -m scripts.report_fineweb_edu', '```', '',
              'Download provenance is in `download_manifest.json` and `edu-remaining7-download.json`; model/input hashes and scoring FLOPs are recorded in each final worker report.', '']
    (root / 'README.md').write_text('\n'.join(lines))
    print(f'Validated {n:,} unique documents and {mass:,} tokens; generated Markdown and CSV tables.')


if __name__ == '__main__':
    main()
