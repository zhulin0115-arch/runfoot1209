# Approved diagnostic GPU check — not formal training

Authorization: 2026-12-13T06:28:57Z, one GPU, maximum20 minutes total,
diagnostics OFF and ON for exactly2 PPO updates each. No automatic retry.

Dedicated command routes diagnostic_entry.py -> diagnostic_bootstrap.py ->
diagnostic_worker.py -> diagnostic_protocol.py. It does not call the old
curriculum_worker.py, formal80-update loop, or straight/transition evaluators.
Optimizer update wrapper enforces2 attempts per case; four total. Fresh original
11432 policy AND optimizer loaded before each case; same seed43,4096envs,
20s original horizon,32steps/update,lr5e-6, unchanged rewards/commands/KL guards.
Snapshot fix remains active. Automatic model checkpoint saves are suppressed;
only diagnostic_result.pt and logs/receipts are output. No candidate promotion.

Deadline is an absolute UTC timestamp supplied at submission, no later than
1200s after start request. Bootstrap SIGALRM uses the remaining time, not a
fresh20min allowance after setup. Child watchdog reserves120s for writeback.
External observer also requests platform stop at the same absolute deadline.
Queue/download time consumes this allowance. Pre-Python startup/teardown and
platform stop latency cannot be forcibly bounded by Python's alarm alone.

Report pass/fail for collector/API/clip contract and cached-term reconciliation.
Report missing terms/terminations/later phases as uncovered, not passed. With
only64controlsteps per case (~.64 simulated seconds/environment), most late
curriculum phases cannot be tested. No full-chain task or safety conclusion.
OFF then ON order, reset/warmup effects and GPU nondeterminism confound final
parameter comparisons and elapsed-time ratios. They are observations, not proof
of causal interference or a reliable throughput benchmark.

CPU verification adds9 protocol/cap/source-contract tests to the existing152
passing diagnostics/guard/evaluator regressions. Stub-runner protocol execution
is not a substitute for real IsaacLab/CUDA validation. No GPU test is considered
successful until outputs and terminal task status are read back independently.