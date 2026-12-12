 # Second-seed straight/stop/turn screening

One GPU task, max1200s worker, fixed model11432, no PPO, no hardware, no retries.
Both gains1/pi and2/pi, fixed request cap0.5rad/s, seed4243,4096envs,45s episode.
Each gain runs one high-speed straight trial (2.5m/s,8s ramp+20s measure) and one
36s start/stop/left-right-turn schedule. Total four cases, not eight.
Seed4242 task181 remains the first-seed reference; no low-speed replay this task.

The transition schedule is unchanged:8s accelerate,4s hold2.5,5s braking
(half environments step-stop, half ramp-stop),4s stand,5s left turn at0.2m/s
and0.25rad/s,5s right turn at0.2m/s and-0.25rad/s,5s final stand.
Heading feedback is active in straight,brake,stand phases only. During commanded
turns manual yaw wins, reference follows actual heading, and release latches the
current heading. Thus feedback does not undo the turn. This explicit override
contract is tested here, not a claim about the user's actual robot controller.

Same previous-observation action timing as earlier diagnostics. Angular body-z
rate is not world-yaw derivative under roll/pitch; label tracking stats accordingly.
Hold-heading-error metrics are null during manual turns and if no valid samples.
Separate terminations and truncations and report survivor bias. A termination
does not necessarily mean a fall. Deadline truncation invalidates acceptance.

Decision: second-seed straight absolute heading, mean/max/P95 path drift and
speedMAE should favor2x without increased endings. Compare phase/cohort speed,
yaw-rate and heading errors during braking,standing,manual-turn/release. Flag
tradeoffs rather than declaring a universal winner. This is screening on two
seeds overall, not hardware acceptance or broad stability certification.