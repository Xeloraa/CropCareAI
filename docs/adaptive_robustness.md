# AD07 — Synthetic robustness to observation dependence and misspecification

Executed locally 2026-12-16 using the existing AD05 Python source, three abstract classes, three actions, four equally weighted priors, base acquisition costs and horizon 2. No image data or model inference. Source cropcare_AD07_robustness.py and result cropcare_AD07_results.json delivered locally; source imports cropcare_AD04_AD05.py.

Construct each class-conditional joint observation distribution as (1-rho) times the product of the marginal channels plus rho times a shared-uniform quantile coupling. Each marginal is first mixed with a uniform distribution with weight epsilon. rho in {0,.5,1}, epsilon in {0,.2,.4}. rho is a mixture weight, not a Pearson correlation coefficient; at rho=1 outcomes share a latent uniform variable but need not be identical. Verify marginal preservation and normalization. Use exact enumeration of possible observation histories. Plan under assumed joint and evaluate under actual joint, preserving the terminal decision chosen under assumed posterior. Compare image-only, nominal independent/no-noise Bellman, conservative fixed assumption rho=.5 epsilon=.2, and oracle Bellman with true joint. Oracle is a synthetic lower-bound comparator, not an implementable empirical benchmark. Costs and deferral loss are as AD05.

| rho | epsilon | nominal loss | conservative loss | oracle loss |
|---:|---:|---:|---:|---:|
|0|0|.139356|.160000|.139356|
|0|.2|.197413|.160000|.160000|
|0|.4|.259006|.160000|.160000|
|.5|0|.149881|.160000|.140438|
|.5|.2|.218202|.160000|.160000|
|.5|.4|.288291|.160000|.160000|
|1|0|.160406|.160000|.133250|
|1|.2|.238992|.160000|.160000|
|1|.4|.317577|.160000|.160000|

Image-only loss .16, coverage .25, accepted accuracy .96. Nominal exceeds baseline loss in seven of nine scenarios. Worst tested scenario rho=1 epsilon=.4: nominal coverage .9573, accepted accuracy .7571, mean queries 1.0026; high coverage is not equivalent to utility. Conservative fixed-assumption policy always stops in this experiment; avoids excess loss but forfeits potential gains; not evidence of a superior adaptive policy. Oracle at rho=1 epsilon=0 improves loss below independent oracle because the artificial coupling supplies exploitable joint structure; dependence need not always reduce useful information. 509 counted assertion checks passed (mass conservation, nonnegative metrics, horizon bounds, matched-assumption risk consistency, oracle lower bound and nominal AD05 reproduction); joint normalization and marginal assertions also executed. Not independent unit-test count.

Decision: retain the adaptive policy as a research prototype; require estimated conditional channels and decision costs, out-of-sample evaluation and calibration before deployment. AD06 remains blocked on documented physical-specimen identities and acquisition labels. No claim of real-world robustness. Four replication runs pending. Next offline checkpoint: implement a data admission validator and preregister empirical evaluation protocol, then application integration of image-only calibrated abstention as separate functionality.