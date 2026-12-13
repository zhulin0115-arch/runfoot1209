# v8 CPU candidate — one native application per case

Built after TASK_20261213_415. The v7 native order gate passed on actual native
source, source SHA256 a359d89299b6d3790deff1aa21795e75e6dffc1d895b48709db0c78a9258a8dc.
P-only finished50controlsteps/16envs with frozen11432 and no updates. The second
case attempted gym.make after the first environment closed; native logs report
Simulation is stopped. Shutting down the app. Full smoke therefore FAILED.

This candidate isolates each case into a separate sequential owned worker.
One AppLauncher/environment lifecycle per process, original11432 reloaded per
case, common absolute deadline, zero automatic retries. Validate each child's
completion/result hashes/normal shutdown before aggregation. First failure
prevents subsequent work. Root success requires both cases and unchanged11432.

172CPUtests(8new lifecycle tests) are not native lifecycle/GPU proof. No v8 GPU
task has been submitted. Previous published v7 remains byte-for-byte unchanged.
Original11432 retained, zero training, no stability/quality improvement claimed.
V7_SCOPE.md and older documents describe earlier versions.