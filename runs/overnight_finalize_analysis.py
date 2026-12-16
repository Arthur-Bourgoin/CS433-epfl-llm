"""Add ties, rank/part imbalance and length statistics to completed analyses."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT=Path('/vast/alili/cs433-overnight-20261215')


def main(source):
    base=ROOT/'analysis'/source
    report=json.loads((base/'report.json').read_text())
    table=pq.read_table(base/'records.parquet')
    scores=table['score'].to_numpy();lengths=table['length'].to_numpy();ranks=table['rank'].to_numpy();parts=np.array(table['part'].to_pylist())
    capped=np.minimum(lengths,1025);details=[]
    for row in report['thresholds']:
        t=row['threshold'];keep=np.ones(len(scores),dtype=bool) if t is None else scores>=t
        bypart={p:{'documents':int(np.sum(keep&(parts==p))),'capped_tokens':int(capped[keep&(parts==p)].sum())} for p in np.unique(parts)}
        rank=row['rank_capped_tokens_reference_layout']
        details.append({'threshold':t,'tied_documents':int(np.sum(scores==t)) if t is not None else None,
          'tied_capped_tokens':int(capped[scores==t].sum()) if t is not None else None,
          'rank_max_min_ratio':max(rank)/min(rank) if min(rank)>0 else None,
          'length_quantiles':{str(q):float(np.quantile(lengths[keep],q)) for q in [.25,.5,.75,.9,.95,.99]} if keep.any() else {},
          'prepared_part_distribution':bypart})
    # Separate supplement: never mutate the hashed report used by prepared specs.
    matched=[]
    for row in report['capacity_matched_thresholds']:
        t=row['threshold'];m=int(capped[scores>=t].sum()) if t is not None else int(capped.sum())
        matched.append({**row,'achievable':t is not None,'actual_capped_tokens':m,
                        'actual_retention':m/int(capped.sum()),'actual_exposure':row['share']*report['T']/m})
    (base/'details.json').write_text(json.dumps({'source':source,'threshold_details':details,'capacity_matched_thresholds':matched,
        'zero_share_exposure':0,'raw_shard_note':'Raw inputs and row counts/hashes in report.json; exact scoring-shard association lives in original archives.'},indent=2)+'\n')


if __name__=='__main__':
    import sys
    main(sys.argv[1])
