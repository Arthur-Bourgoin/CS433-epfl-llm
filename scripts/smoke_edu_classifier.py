"""CPU sanity check using diagnostic texts only; these are never training data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    import torch
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    from scripts.score_fineweb_edu import integer_score
    texts=["This is a test sentence.",
           "A fraction represents part of a whole. To add fractions with the same denominator, add the numerators and keep the denominator. For example, 2/7 plus 3/7 equals 5/7.",
           "Log in. Forgot password? Subscribe. Buy now. Contact us. All rights reserved."]
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(args.model,local_files_only=True,attn_implementation="eager").eval()
    with torch.inference_mode():
        scores=model(**tokenizer(texts,return_tensors="pt",padding=True,truncation=True,max_length=512)).logits[:,0].tolist()
    assert all(-10<s<10 for s in scores)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        raw=base/"raw/HuggingFaceFW--fineweb/sample-10BT/train"
        raw.mkdir(parents=True)
        pq.write_table(pa.table({"text":texts+[texts[0]]}),raw/"00000.parquet")
        command=[sys.executable,"-m","scripts.score_fineweb_edu","--model",str(args.model),
                 "--base-dir",str(base),"--shards","1","--batch-size","2","--device","cpu",
                 "--database",str(base/"scores.sqlite"),"--output",str(base/"summary.json")]
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        first=json.loads((base/"summary.json").read_text())
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        second=json.loads((base/"summary.json").read_text())
        assert first["documents_scored"]==3 and first["new_documents"]==3
        assert second["documents_scored"]==3 and second["new_documents"]==0
        assert first["tokens_scored"]==second["tokens_scored"]
    report={"diagnostic_only":True,"device":"cpu","parameters":sum(p.numel() for p in model.parameters()),
            "results":[{"text":t,"score":s,"int_score":integer_score(s)} for t,s in zip(texts,scores)],
            "duplicate_dedup_test":"passed","resume_without_rescoring_test":"passed",
            "note":"No real FineWeb throughput or A100 memory measured; cluster SSH unavailable."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__": main()
