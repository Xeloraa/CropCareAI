# RD01 — Mathematical derivation inventory and study sequence

Working syllabus aligned to CropCare V2 implementation. Aim: reproduce and explain every central formula, state assumptions, derive a numerical example, and connect it to code. Twenty-four modules, proposed as one or more handwritten pages each; page count is a planning guide, not completed student work.

| Module | Mathematics and derivation target | Project connection |
|---|---|---|
| M01 | RGB image tensor, indices, affine normalization | 224×224×3 preprocessing |
| M02 | Discrete convolution and cross-correlation, stride/padding output size | CNN feature extraction |
| M03 | Depthwise and pointwise convolution; parameter-count derivation | MobileNetV2 |
| M04 | Matrix multiplication, feature vectors, linear maps | Shared encoder and prediction heads |
| M05 | Residual mapping, nonlinear activation, chain rule | CNN architecture |
| M06 | Dot products, scaled attention and weighted feature sums | DINOv2 frozen representation probe |
| M07 | Softmax normalization and numerically stable log-sum-exp | Disease logits to probabilities |
| M08 | Categorical cross-entropy and negative log-likelihood | Disease/variety losses |
| M09 | Standardisation, inverse transform, MSE versus MAE | Age prediction |
| M10 | Multi-task loss and gradient addition | E02/E03 weighted heads |
| M11 | Partial derivatives, gradient descent, AdamW update | Full fine-tuning |
| M12 | Hamming distance, graph adjacency, connected components | DA03–DA04 partition isolation |
| M13 | Confusion matrix, precision, recall, F1, macro averaging | Ten-class performance |
| M14 | Temperature scaling, NLL optimisation, argmax invariance | Calibration |
| M15 | Multiclass Brier, ECE bin weighting, reliability | Probability quality |
| M16 | Indicator functions, selective risk, coverage, AURC | Abstention |
| M17 | Paired differences and grouped resampling | V03 uncertainty |
| M18 | Sample mean, standard deviation, training randomness | V04 replication protocol |
| M19 | Conditional probability and smoothed joint likelihood | AD01 age/variety table |
| M20 | Shannon entropy, conditional entropy, mutual information | Acquisition ranking |
| M21 | Bayesian posterior, power likelihood, cross-fitting | AD01/AD02 conservative fusion |
| M22 | Expected loss and reject decision | Selective diagnosis objective |
| M23 | Bellman recursion, backward induction, value of information | AD04–AD05 sequential stopping |
| M24 | Joint probability, mixture distributions and model mismatch | AD07 correlated observations |

## Core derivation targets (notation in LaTeX)

1. For logits z_k, p_k = exp(z_k/T)/sum_j exp(z_j/T). T>0 preserves the ordering of logits, so temperature scaling changes confidence but not the argmax classification (assuming identical tie handling). Show stable evaluation by subtracting max logit before exponentiation.
2. Multitask objective L = CE_d + .2 CE_v + .2 MSE_a. Standardized age a*=(a-mu)/sigma uses training statistics. Chain rule yields gradient of shared parameters as sum of weighted component gradients. MAE in days uses inverse transformation, not the training MSE unit.
3. F1_k=2TP_k/(2TP_k+FP_k+FN_k), macro-F1=(1/10)sum_k F1_k. Accuracy=sum diagonal/N. Example E03 1498/1556; show why per-class averaging differs from prevalence-weighted accuracy.
4. Coverage = A/N; accepted accuracy = C/A, where A is accepted count, C correct accepted. E03: 1450/1556, 1428/1450. Total 58 errors, accepted 22, deferred 36. Rejection alone does not prove distribution-shift robustness.
5. Cluster bootstrap: each resampled group multiplicity W_g contributes to both confusion matrices C_m*=sum_g W_g C_mg. Recompute metric difference per draw; take empirical 2.5/97.5 percentiles. Distinguish sample variability from training variability.
6. Metadata likelihood: for class y, joint age-bin/variety cell estimate (n_y,m+1)/(n_y+K), K number of joint cells. Bayes update p'_y proportional to p_y times likelihood under conditional-independence assumption. AD02 power lambda softens this update; not generally a coherent conditional likelihood.
7. For action channel C_a(y,o), w_o=sum_y p_y C_a(y,o). Posterior p'_y=p_y C_a(y,o)/w_o for w_o>0. Show sum_o w_o p'_y=p_y and information gain H(p)-sum_o w_o H(p')=I(Y;O) >=0. This is established information theory.
8. With unit incorrect loss and deferral loss d, MAP diagnosis has expected loss 1-max p; terminal risk R(p)=min(1-max p,d). Derive acceptance threshold max p >= 1-d; this is a theoretical cost rule, not a claim that the application .90 threshold has a measured agricultural cost.
9. Finite horizon V_0=R; V_h(p,A)=min(R(p), min_a[c_a+sum_o w_o V_(h-1)(p',A minus a)]). Explain backward induction and conditional independence. With two .75-reliable independent binary observations, uniform prior, .01 cost each and .20 deferral loss: one observation leaves .75 confidence; two agreeing give .90; P(agreement)=.625. Total loss .0625 + .375(.20) + .02 = .1575. Myopic no-query loss .20. Synthetic example, not measured agricultural improvement.
10. AD07: each marginal C_e=(1-epsilon)C+epsilon U; joint distribution mixes independent product and shared-uniform quantile coupling with weight rho. rho is not Pearson correlation; demonstrate why identical marginals do not guarantee independent joint evidence.

## Learning checks

For each module, independently write definitions, dimensions/units, assumptions, derivation, example, code location, interpretation and a limitation. Include an oral explanation without looking at notes and a small calculation. Do not mark modules mastered on the basis of the written material alone. The study sequence is planned; current learning progress must be assessed through the user's own exercises. Primary technical sources: original training scripts E01–E04, diagnostics scripts, S01 dataset audit, AD01/AD02/AD04–05/AD07 records, V03/V04/V05. Bibliographic references for established methods to be verified in the report drafting stage.
