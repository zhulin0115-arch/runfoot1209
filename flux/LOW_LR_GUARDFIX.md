Task152 failed its first smoke update because its fixed-LR guard still expected
1e-5 while the authorized algorithm and optimizer used5e-6. This is an execution
failure, not evidence of divergence or a performance result.

This explicitly authorized replacement trial keeps original11432, lr5e-6,
2CUDA smoke updates then discards all smoke state and restores original11432
policy AND optimizer, max80formalupdates,1GPU,2400secondworker alarm,
4096environments,seed43,8paired evaluationsseed4243. No automatic retry.

Only guard/wiring changes from152: the worker explicitly supplies expected LR
5e-6; guard verifies a positive finite target and checks algorithm AND optimizer
LR at installation and before/after updates. KL mean limit.02 and pre-update
replay KL max limit1e-4 remain unchanged, as do rewards, commands and gains.

14CPU tests exercise actual vendorPPO/snapshot/guard at5e-6, two consecutive
updates, exact reproduction of152's old failure, LR drift and genuine KL failure.
118 existing evaluator regressions are rerun. Neither CPU tests nor successful
smoke constitute improved locomotion, hardware qualification or model promotion.
