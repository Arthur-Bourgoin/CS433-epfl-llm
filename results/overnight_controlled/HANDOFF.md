# Overnight controlled filtering — live handoff

Updated 2026-12-16T09:15:12.544147+01:00

No posterior-mean or Thompson batches generated/submitted. The previous adaptive round is complete and preserved.
Best original submission candidate and its parent/tokenizer/evaluation are copied with SHA256 checks under `protected/`.

## Status
{"children": 29, "shared_reference": 1}
Complete matched filter panels: 17
Controller error: None

## Retention (official tokenizer, BOS-inclusive, cap 1025)
| Source | Threshold | Documents | Raw tokens | Capped tokens | Retention |
|---|---:|---:|---:|---:|---:|
| fineweb | 2 | 1831789 | 1819857733 | 1149042326 | 100.00% |
| fineweb | 2.25 | 1255700 | 1281063661 | 797351157 | 69.39% |
| fineweb | 2.5 | 849641 | 885059860 | 545234625 | 47.45% |
| fineweb | 2.75 | 559596 | 592507333 | 362820317 | 31.58% |
| fineweb | 3 | 351299 | 376141987 | 230154053 | 20.03% |
| fineweb | 3.25 | 205687 | 223856497 | 136056765 | 11.84% |
| fineweb | 3.5 | 107608 | 119452641 | 71772332 | 6.25% |
| finemath | None | 6697418 | 11126488759 | 5279331110 | 100.00% |
| finemath | 3.5625 | 6108634 | 10118718194 | 4821583913 | 91.33% |
| finemath | 3.6875 | 5054539 | 8361921359 | 4003326773 | 75.83% |
| finemath | 3.921875 | 3344640 | 5597655033 | 2677148701 | 50.71% |
| finemath | 4.21875 | 1706776 | 3001138490 | 1409071418 | 26.69% |
| codeparrot | None | 470278 | 2381840413 | 442956933 | 100.00% |
| codeparrot | 1.5 | 450797 | 2187436450 | 427355342 | 96.48% |
| codeparrot | 1.75 | 410090 | 1893970608 | 390132684 | 88.07% |
| codeparrot | 2 | 335639 | 1458118358 | 320142819 | 72.27% |
| codeparrot | 2.25 | 232994 | 947356991 | 221969678 | 50.11% |
| codeparrot | 2.5 | 135592 | 526620791 | 128535208 | 29.02% |
| codeparrot | 2.75 | 69832 | 257654209 | 65666273 | 14.82% |
| codeparrot | 3 | 33236 | 115334593 | 30863685 | 6.97% |

## Interpretation and limitations
- Reference-layout threshold capacities are a diagnostic proxy. Exact rebuilt train/val/rank capacity is stored under `prepared/` before training.
- Native FineMath score provenance is recorded; no replacement classifier or corpus expansion.
- 18 common recipes and two repetitions per screening parent. Same seed 42, as required by the runner. q children are not independent parent replications.
- Moderate cross-share comparisons gate D*. Multiple changed filters are not combined automatically; only one supported change can pass the conservative gate.
- Random size-matched controls and independent filter-effect parent repetitions are deferred until matched panels complete; not claimed as executed.
- Exact old-checkpoint reevaluation and detailed runtime/test-failure categorization remain follow-ups; static diagnostics are in diagnostics.json.
- Cutoffs: D* decision 04:30, new parents 06:00, new SFT 08:00 on Dec 16 (cluster +01:00).
- Campaign 3 is a predefined 35-point backlog, admitted only after the filtering gate; no arbitrary dataset winner is inferred from incomplete panels.
- Final surrogate fitting for a new D* requires compatible normalized campaign observations and grouped diagnostics. Direct screening records remain separate; no incompatible pooling.

## Follow-up commands
Inspect `screening-workflow.json`, `existing-workflow.json`, `decision-status.json` and `logs/`.
Regenerate this report with `python runs/overnight_handoff.py`. Do not launch Task D without new team approval.
