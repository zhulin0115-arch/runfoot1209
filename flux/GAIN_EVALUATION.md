 # Fixed-weight heading-gain counterfactual

One Isaac Lab / Isaac Sim headless GPU task, four cases, no PPO updates:
model11432 only; gain1/pi vs2/pi crossed with1.0 and2.5m/s; cap stays0.5rad/s.
4096envs,seed4242,8s ramp+20s measurement,45s horizon per case.
Same policy interface and one-control-step observation/command timing as task171.
No hardware access or deployment. No automatic task retries. Worker1200s hard alarm.
This is a simulation diagnostic, not a hardware acceptance test.

## Hypothesis and decision

Higher heading gain reduces measurement mean absolute heading error and lateral
excursion without increasing terminations/truncations, worsening speed MAE or
increasing P95 maximum lateral excursion. Review all metrics, not signed means.
Single-seed result cannot establish cross-seed superiority or hardware readiness.
The previous 1x results are a reference; replaying1x provides matching new
control-rate telemetry and a consistency check, not additional training.

## Additional telemetry

At every control step, split horizontal position displacement using the
midpoint yaw into forward and cross-heading projection on initial lateral axis.
Their sum algebraically equals the position increment; report closure residual.
This is a kinematic convention, not physical contact-slip attribution.

Separately rotate all three body velocity components using full wxyz quaternion
into the fixed initial-heading lateral axis and trapezoid-integrate each.
Report position-minus-integral residual explicitly. Discretization and physics
sampling mean this velocity integration is not exact displacement attribution.
Measurement means and per-env distributions survive the bounded event mirror.
Per-env arrays and1Hz traces are also retained in compressed trajectory bundles
inside evaluation_result.pt for native checkpoint collection. Independent
download and hash checking are still required before claiming retrievability.