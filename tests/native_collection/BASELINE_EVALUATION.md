## Opt-in original-policy evaluation

`ppo_entry.py --pilot-task <task-id> --source-revision <commit> --baseline-eval`
is a mutually exclusive, explicit evaluation mode. It is not training smoke and
does not replace the default training path. It uses the same original verified
input, 4096 simulated environments, interface/contact guards and unchanged
`evaluate()` function as the preceding candidate.

- Original input policy only; no newly produced policy or optimizer checkpoint.
- Requests zero PPO updates. Calls to learn, algorithm update and optimizer step
  are blocked during evaluation; unchanged model/optimizer/input are checked.
- Seed 4242; target speeds 2.5, 2.85 and 3.25 m/s. Each is an 8-second ramp plus
  10-second measurement, with 18-second survival accounting. Contact sampling
  is at control rate and may miss short impacts; other metrics have survivor bias.
- 900-second worker alarm, existing initialization watchdog and child cleanup
  reserve. These are application deadlines, not a billing or release guarantee.
- Results are written to local JSON, emitted together in the completion event,
  and logged as `BaselineEval/*` TensorBoard scalars. Their chart steps are
  `round(command_mps * 100)`, not training iterations. Platform retrieval still
  needs independent verification after the task completes.
- The result is a **re-measured baseline**, not recovered historical numbers.
  Cross-task simulator nondeterminism remains possible. It is not a multi-seed
  benchmark or hardware-safety approval.
- Do not substitute a training-produced checkpoint merely because its filename
  resembles the original checkpoint name. This mode uses the hash-verified
  original from the mounted input archive.

Offline verification: 20 new CPU tests, including complete-module default/smoke
AST equivalence against the preceding source, unchanged evaluation function,
zero-update enforcement, mutation detection, invalid results, and chart output.
These tests use toy objects; they are not GPU/Isaac/platform validation.