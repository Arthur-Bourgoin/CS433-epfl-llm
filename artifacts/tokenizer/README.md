# Fixed project tokenizer

These are the shared tokenizer files used by the baseline and filter campaigns,
copied from `/nfs/alili/cs433-nanochat/tokenizer/` on the cluster.

- `tokenizer.pkl`: 32,768-token encoding, trained with rustbpe on approximately
  2 billion characters from the standard four-shard FineWeb source; used through tiktoken.
- `token_bytes.pt`: token byte lengths for bits-per-byte evaluation.

To reuse them, copy both files into `$NANOCHAT_BASE_DIR/tokenizer/`. The canonical
rebuild command remains `python -m scripts.tok_train`, with no options.

SHA256:

```text
38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459  tokenizer.pkl
39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996  token_bytes.pt
```
