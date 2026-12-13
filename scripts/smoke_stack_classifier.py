"""Diagnostic loading and cache-resumption test; synthetic texts never used in training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    import torch
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from scripts.score_stack_edu import integer_score
    torch.set_num_threads(4)
    texts=["print('Hello, world!')", 'def mean(values):\n    """Return the arithmetic mean of a nonempty list."""\n    if not values:\n        raise ValueError("empty list")\n    return sum(values) / len(values)\n', "# generated file\nx = 1\n"*100]
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(args.model,local_files_only=True,attn_implementation="eager").eval()
    assert sum(p.numel() for p in model.parameters())==124187137
    with torch.inference_mode():
        scores=model(**tokenizer(texts,return_tensors="pt",padding=True,truncation=True,max_length=1024)).logits[:,0].tolist()
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp); raw=base/"raw/codeparrot--codeparrot-clean/default/train"; raw.mkdir(parents=True)
        pq.write_table(pa.table({"content":texts+[texts[0]]}),raw/"00000.parquet")
        command=[sys.executable,"-m","scripts.score_stack_edu","--model",str(args.model),"--base-dir",str(base),
                 "--shards","1","--batch-size","2","--device","cpu","--database",str(base/"scores.sqlite"),"--output",str(base/"summary.json")]
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        first=json.loads((base/"summary.json").read_text())
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        second=json.loads((base/"summary.json").read_text())
        assert first["documents_scored"]==3 and first["new_documents"]==3
        assert second["documents_scored"]==3 and second["new_documents"]==0
    report={"diagnostic_only":True,"device":"cpu","parameters":124187137,
            "results":[{"text":t,"score":s,"int_score":integer_score(s)} for t,s in zip(texts,scores)],
            "dedup_and_resume":"passed"}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__": main()
