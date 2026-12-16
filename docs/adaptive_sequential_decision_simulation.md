# AD04–AD05 — Sequential decision mathematics and synthetic verification

2026-12-16. Formulation: state (p,A,h), posterior over disease classes, unused actions, remaining acquisition budget. For hypothetical action a with row-stochastic channel C_a(y,o)=P(o|y,a), predictive probability w_o=sum_y p_y C_a(y,o); posterior p'_y=p_y C_a(y,o)/w_o. This assumes conditional independence of observations given class and action, an assumption requiring empirical validation. Information gain in bits: H(p)-sum_o w_o H(p'). Established Bayesian experimental design criterion; see Huan, Jagalur and Marzouk, Optimal experimental design: formulations and computations, Acta Numerica 2024, https://doi.org/10.1017/S0962492924000023 (publisher article URL https://www.cambridge.org/core/services/aop-cambridge-core/content/view/38BBD0DC1A0386FDF306B6C0167DF7D9/S0962492924000023a.pdf/optimal_experimental_design_formulations_and_computations.pdf).

Terminal risk R(p)=min(1-max_y p_y,d), with unit loss for wrong diagnosis and deferral loss d. Correct diagnosis loss zero. For each action cost c_a>0, Bellman recursion V_h(p,A)=min(R(p), min_a[c_a+sum_o w_o V_{h-1}(p',A minus a)]); V_0=R. This optimizes expected diagnostic loss plus acquisition cost under the assumed channels; entropy reduction alone does not optimize this decision objective.

## AD05 execution
Locally executed Python exact probability-tree enumeration (not Monte Carlo), 3 abstract classes, 3 hypothetical actions, at most 2 distinct observations. Four equally weighted starting beliefs [.60,.30,.10], [.45,.45,.10], [.35,.20,.45], [.96,.02,.02]. Channels (rows truth, columns outcome): A [[.80,.15,.05],[.20,.70,.10],[.55,.15,.30]], B [[.65,.25,.10],[.10,.80,.10],[.10,.25,.65]], C [[.90,.05,.05],[.05,.90,.05],[.05,.05,.90]]. Costs [.025,.05,.09] scaled by .5,1,2,4. Deferral loss .20. All values chosen for synthetic verification, not estimated agricultural costs. Six policies: image-only, fixed order A/B/C, uniform random remaining action, entropy gain per cost, myopic minimum expected risk, finite-horizon Bellman. Heuristics share a one-step expected-loss gate applied to selected action (random can stop if sampled action fails gate; fixed does not skip to later action). This is one baseline specification, not best possible fixed/random policy.

| Policy | Expected total loss (base costs) | Coverage | Accepted accuracy | Mean queries |
|---|---:|---:|---:|---:|
| Image only | .160000 | .250000 | .960000 | 0 |
| Fixed | .160000 | .250000 | .960000 | 0 |
| Random | .153568 | .472969 | .949058 | .292292 |
| Entropy/cost | .154775 | .478000 | .944561 | .305000 |
| Myopic risk | .139356 | .921813 | .946234 | .948750 |
| Bellman | .139356 | .921813 | .946234 | .948750 |

At half costs Bellman/myopic loss .102278; at double and quadruple costs all stop with loss .160000. At base costs Bellman equals myopic; no demonstrated look-ahead benefit in that scenario.

Separate exact counterexample: two independent binary channels, each 75% reliable, uniform prior, acquisition costs .01 each, deferral .20. One observation alone leaves posterior confidence .75, so one-step rule defers without acquisition (loss .20). Two agreeing observations yield .90 confidence; agreement probability .625. Bellman acquires both, coverage .625, expected loss .1575 (error mass .0625 + deferral loss .075 + cost .02). This verifies that a one-step gate can miss valuable combinations. 112 assertion checks passed (normalization, posterior expectation, nonnegative information gain, probability mass, horizon bounds, optimality relative to enumerated baselines, limiting cases and counterexample).

Local deliverables cropcare_AD04_AD05.py and cropcare_AD05_results.json. No real images, saved model outputs, test data or GPU used for this experiment. These results verify mathematical behavior under assumed channels, not improved CropCare field diagnosis. AD06 requires specimen-linked observations and empirical channel estimation. Next offline checkpoint: robustness to channel misspecification and correlated evidence; real-world deployment remains gated.
