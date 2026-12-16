# RD05 — Scientific discussion, limitations and future research

16 December 2026. Working discussion chapter. The interpretation below is grounded in RD03–RD04 and the underlying V03, AD01–AD08, AP02–AP04, V05 and EX01B records. It is not a final empirical conclusion.

## 1. Predictive performance and architectural trade-offs

The selected EfficientNetV2-S configuration (E03) achieved a disease macro-F1 of 96.32% on the S01 validation partition, compared with 94.71% for multi-task MobileNetV2 (E02). The paired prediction comparison is more informative than the two aggregate values alone: E03 correctly classified 29 examples missed by E02, but missed 12 correctly classified by E02. Thus E03 reduced the observed number of errors from 75 to 58, rather than uniformly replacing E02's correct decisions. The relative reduction was 22.67%. Class-specific improvements were not uniform; brown spot F1 decreased slightly. The paired group-resampling intervals in V03 and RD01 both exclude zero for accuracy and macro-F1 differences, conditional on the selected checkpoints and observed validation sample. The two resampling runs did not reproduce identical endpoints, and both records must be retained.

The increase in predictive performance was accompanied by a substantial engineering cost. E03 has approximately 8.98 times as many parameters as E02 and requires 5.15 times its median single-thread forward latency in AP02. This motivates retaining two deployment candidates rather than defining a universally superior model. The experiment does not establish a mobile-device latency, memory or energy advantage under field conditions. Model architecture, pretrained weight recipe and training stochasticity cannot be separated completely by these comparisons. E04's inferior frozen-representation result should be interpreted as a negative result for that particular probe, not evidence against vision transformers generally.

## 2. Confidence, coverage and diagnostic utility

Temperature scaling improves the recorded negative log-likelihood and Brier score for the evaluated configurations without changing their predicted class ordering. E03's calibrated NLL is lower than E02's, although its calibrated ECE is higher. The metrics capture different properties of probability quality and should not be collapsed into a single assertion that one model is better calibrated.

At the 0.90 threshold, E03 accepts 1,450 validation images, 1,428 of which are correct; E02 accepts 1,370, of which 1,349 are correct. The 80 additional accepted predictions comprise 79 additional correct and one additional incorrect prediction in aggregate. These are net count differences, not evidence that the acceptance sets are nested. The approximately 98.5% accepted accuracy is conditional on the accepted subset and must be presented with its corresponding coverage. It is not whole-population accuracy or a guarantee about an unfamiliar photograph. The threshold was chosen as a provisional screening rule, not derived from measured agricultural costs. The validation set was reused for model selection and calibration; independent probability-quality measurements remain necessary.

## 3. Negative and limited findings from metadata fusion

AD01 showed that recorded variety and age could increase the number of accepted predictions without consistently improving classification or calibration. For E03, 33 additional accepted predictions accompanied 11 additional wrong accepted predictions in aggregate. AD02's tempered update reduced the influence of the metadata likelihood. It improved the all-image count of correct classifications by two for each architecture, but neither architecture improved accepted accuracy at matched coverage, NLL or area under the risk-coverage curve. The E02 aggregate counts nevertheless leave open a limited utility advantage if obtaining the metadata is sufficiently inexpensive.

A plausible explanation is that the photograph already contains information about age and variety, so multiplying by a marginal class-conditional metadata likelihood can count some evidence twice. This is a hypothesis consistent with the experiment design, not an experimentally identified causal mechanism. The auxiliary predictions and the metadata associations could also reflect collection-specific structure. Recorded metadata was supplied as an oracle, and real user response accuracy and availability were not measured. Cross-fitting the postprocessor in AD02 does not undo encoder selection on the full validation partition.

### 3.1 Derived cost sensitivity of the observed aggregate counts

To relate the exploratory metadata experiments to the AD04 decision objective, define the descriptive sample loss

$$\widehat J(d,c)=\frac{W+d(N-A)+cQ}{N},$$

where $W$ is the wrong accepted count, $A$ the accepted count, $Q$ the number of requested attributes, $N=1556$, $d$ the deferral loss and $c$ the cost of one metadata answer. Wrong acceptance has unit loss. The difference between a fusion policy and its own image-only comparator is

$$N\Delta\widehat J=\Delta W-d\Delta A+cQ.$$

A policy improves this sample objective only if $cQ<d\Delta A-\Delta W$. This is an algebraic sensitivity analysis of previously recorded aggregate results, not a new inference experiment, estimated field costs or a confidence interval.

| Experiment | Extra accepted | Extra wrong accepted | Queries | Numerator of loss difference | Max query cost for improvement at d=.20 |
|---|---:|---:|---:|---|---:|
| AD01 E02 adaptive | 44 | 10 | 346 | 10-44d+346c | -.003468 |
| AD01 E03 adaptive | 33 | 11 | 186 | 11-33d+186c | -.023656 |
| AD02 E02 tempered | 12 | 0 | 386 | -12d+386c | .006218 |
| AD02 E03 tempered | 6 | 3 | 200 | 3-6d+200c | -.009000 |

The query counts are reconstructed by rounding the recorded mean query count times N (AD01 E03's 186 is also explicitly recorded). Each policy is compared only with the corresponding experiment's own image-only baseline. Negative break-even query costs indicate no improvement even when questions are free at the illustrative deferral loss .20. At d=.20 and c=.01, all four policies increase the sample objective: respectively .002995, .004023, .000938 and .002442 per image. At d=.20, AD02 E02 tempered could reduce this objective if each question costs less than .006218 in the chosen normalised loss units. No real-world cost estimates support these values. A future analysis should use paired per-image outcomes, uncertainty intervals, actual acquisition burden and predeclared costs. No tuning or deployment decision should be based solely on these exploratory break-even calculations.

## 4. Sequential observation planning and robustness

AD05 establishes the behaviour of the finite-horizon decision rule under explicitly assumed observation channels. At the base synthetic costs, expected loss falls from .160000 for immediate stopping to .139356 for both the myopic and Bellman policies, a relative reduction of approximately 12.90% within that artificial scenario. Since myopic and Bellman values agree there, the scenario does not demonstrate a benefit from additional planning depth. The separate binary-channel example demonstrates the narrower mathematical point that two observations can be jointly worthwhile when neither passes a one-step acquisition gate alone. These examples verify reasoning and implementation under specified distributions; they do not measure the value of taking a second photograph of a rice plant.

AD07 qualifies the apparently favourable synthetic result. The nominal policy exceeds image-only loss in seven of nine dependence/noise scenarios; the worst tested loss is .317577, approximately 98.49% above the .16 stopping baseline. Its high coverage accompanies reduced accepted accuracy. A conservative fixed-assumption policy avoids that excess loss by always stopping, and consequently cannot establish a useful robust acquisition strategy. The oracle is a comparator with access to the artificial true joint distribution, not an available field policy. Dependence is not inherently harmful: the shared-latent example can contain useful joint structure. What matters is whether the policy models that structure adequately.

The central implication is therefore conditional: acquisition has potential value only when the evidence model, cost model and available actions are appropriate. Accurate marginal probabilities are insufficient to establish a valid model of joint evidence. The work supports investigating conditional observation models rather than deploying the current synthetic policy.

## 5. Limitations and threats to validity

| Threat | Consequence | Required mitigation |
|---|---|---|
| Similarity groups are not confirmed plant or field identities | Residual acquisition dependence and site leakage may persist | Obtain source identifiers and independent field/site sampling |
| Validation reused for checkpoint selection and temperature fitting | Conditional estimates may be optimistic | Complete V04 and freeze V05 before reserved inference |
| One original seed per configuration | Unknown training variability | Execute seeds 43 and 44 with matched protocols; report all seeds |
| E04 frozen probe differs from fine-tuned CNN protocol | Architecture effects are confounded | Matched fine-tuning comparison if resources permit |
| E01 per-image logits unavailable | No fresh paired E01 analysis | Recover original diagnostics or rerun without test access |
| Oracle metadata and marginal likelihood assumption | May misrepresent real acquisition | Train conditional fusion using training-only out-of-fold outputs; measure metadata reliability |
| No documented linked specimen observations | No empirical sequential image-acquisition result | Apply AD08 admission review; estimate channels from training specimens |
| Artificial loss and observation costs | Unknown agricultural decision utility | Obtain stakeholder-informed costs and report sensitivity |
| External data download unavailable | No external generalisation estimate | Acquire authorised RiceLeafBD files and original S01 references; adjudicate overlap |
| CPU timing on synthetic images and a virtual processor | No physical-device or energy performance claim | Repeat on target hardware using representative inputs |
| Browser networking tested through a local bridge | Live service behaviour not established | Verify real HTTP and deployment paths, review Burmese language |
| Partial repository synchronisation and data-use restrictions | Remote source not yet independently executable or cleared for release | Preserve exact source, transfer missing files and verify applicable permissions |

## 6. Prioritised follow-up work

The first dependency is V04's four validation-only replication runs. Review the resulting evidence and complete the pre-test approval gate, then evaluate the original locked seed-42 comparison on the 1,570 reserved S01 images. V05 is an independent partition comparison within the same source, not an external field test and not a seed-averaged test comparison. In parallel, EX01 requires acquisition and overlap review of the external dataset before scoring. AD06 requires genuine linked specimens, reference labels and sufficient class/action support; an arbitrary similarity group is not a substitute. The future empirical protocol should compare image-only, simple multiview aggregation, fixed/random, entropy, myopic risk and finite-horizon planning under common budgets and stopping rules. Fit on training groups, calibrate on validation groups, and retain an untouched specimen/plant-level test partition.

Only after those empirical gates should the report claim independently evaluated performance or improvement in real sequential acquisition. The application should remain a research screening prototype with explicit deferral and appropriate specialist referral. Current image-only integration is distinct from the unvalidated adaptive policy. A public release also requires source synchronisation, data-use review and appropriate documentation of student contributions and assistance.

## 7. Provisional conclusion

CropCare V2 currently demonstrates a reproducible comparison of selected rice disease screening configurations, a calibrated abstention pathway, and measurable computational trade-offs in a specified local environment. Its metadata pilots provide useful negative and limited evidence; its mathematical simulations reveal both the potential value of sequential acquisition and sensitivity to model misspecification. The findings do not establish a general improvement from additional photographs. The intended contribution is a carefully bounded application-specific investigation of diagnosis under uncertainty, rather than a claim to have invented the underlying decision-theoretic methods.

Next: RD06 assemble a clearly labelled interim research report and evidence register. Keep unresolved results absent, not estimated or invented. Student verification and authorship review precede any submission.

## Evidence pointers

RD03 methods; RD04 results; V03 paired comparison; RD01 bootstrap sensitivity; AD01 and AD02 metadata experiments; AD04–AD05 decision simulation; AD07 robustness; AD08 admission and empirical protocol; AP02 computational benchmark; AP03 browser verification; AP04 source synchronisation; V04/V05 repetition and final evaluation design; EX01B external acquisition blocker; RD02 bibliography and licence gate. No new inference, training or dataset access was performed in RD05.
