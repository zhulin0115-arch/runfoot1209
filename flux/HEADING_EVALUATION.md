 # Heading-held simulation counterfactual

One authorized GPU task,1GPU,max1200s,0PPO,no automatic retry,no robot changes.
Compare11000/11432 at1.0/2.5mps,4096environments,test seed4242,8s ramp+20s
measurement,45s horizon. Open-loop reference is completedTASK_20261212_164.
No rerun of the open-loop cases. Inputs,policy weights,contact checks and path
statistics are unchanged; only explicit heading feedback is enabled.

Each initial trajectory latches its own world yaw immediately after reset.
At every step request wz=clip(wrap(yaw_initial-yaw_current)/pi,-0.5,+0.5).
Native is_heading_env staysFALSE to prevent native random-heading targets from
overwriting this request. heading_holdTRUE denotes our explicit feedback, not
the native flag. vy remains0; forward command and ramps unchanged. Ended envs
receive zero feedback and never relatch after autoreset.

Requests are set before env.step; inference consumes the previously returned
observation, same timing as the open-loop test. First action may see reset-
sampled commands. Saved command traces describe issued pre-step requests, not
the exact command component consumed by that action. One-control-step command
observation latency is retained for comparability, not hidden.

All original initial-frame trajectories/distributions/termination accounting
remain. Add per-environment measurement mean signed/absolute requestedwz,
saturation fraction,absolute pre-step heading error,and max absolute requestedwz
over full trajectory. Their survivor distributions are emitted in bounded metric
groups; compressed all-environment paths include commands at1Hz. Generated
file size/SHA receipts do not establish independent platform downloadability.

This P loop holds heading only; it has NO lateral-position feedback. It can
reduce turning without removing side-slip or restoring the starting line.
Same gain as capturedtraining/simulationadapter; limit±0.5rad/s matches the
simulationadapter and differs from training±1rad/s. This does NOT deploy or
modify that adapter, bypass its loopback guard,or replace its pinned model.
Single-seed simulator diagnostic,not hardware acceptance or tuning of gains.