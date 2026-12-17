# Initial scientific and operational notes

- Deadline explicitly supplied by user as 12 hours from 01:23:30 CET:
  December17 13:23:30 CET. Reserve75 minutes plus workload/queue estimates.
- Original final policies48.7768% and48.7695% remain protected with independent
  rollback verified by the supplied preflight. Nine autonomous tests passed.
- RL sources prepared through the unchanged official catalog; subsequent preflight
  verifies math/code/balanced modes. No synthetic examples or evaluation additions.
- Site allocates an entire eight-GPU node per job irrespective of requested GRES.
  Scientific workers remain SFT8 ranks, RL4 ranks, eval1 visible GPU. Full allocation
  cost is reported separately from active-rank estimates by the site wrapper.
- Initial eval/RL failures were GPU visibility assertions before compute. Failed
  evidence is retained; reviewed RL reruns have explicit repeat registrations and
  evaluation recovery uses the existing bounded rescore path.
- Four first eligible evaluations are recorded. Best at this early snapshot is
  42.5848% on the60/40 parent with LR1.2 and microbatch8; no improvement over the
  protected finalist. This is not a controlled LR-only comparison to the historical
  microbatch16 run. Use matched current-regime controls.
- Two official RL pilots have started: math-only from90-sft-148 and code-only from
  60-sft-148. Early reward logs are evidence of execution, not benchmark gains or
  strict-budget eligibility. Near-budget starts are exploratory; rank by actual
  checkpoint ledgers and preserve the original starts.
- CPU Slurm controller runs bounded admission passes and renews after10500 seconds.
  Current controller222035; output root `/vast/alili/cs433-final-autonomous-20261217`.
  No official submission or repository push performed.
