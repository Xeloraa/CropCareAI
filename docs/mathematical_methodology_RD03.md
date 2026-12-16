# RD03 — Mathematical methodology

**Working methods chapter — 16 December 2026.** Grounded in the recorded S01 data audit, E01–E04 training implementations, diagnostic scripts and AD01–AD08 experiment records. Established methods are attributed to the literature register (RD02); project-specific protocol choices are identified below. This chapter describes completed methods and explicitly designated planned evaluations. It does not report new experimental outcomes.

## 1. Dataset representation and partitioning

Each retained observation is represented by $(x_i,y_i,v_i,a_i,g_i)$, where $x_i$ denotes an RGB photograph, $y_i$ one of ten disease/normal categories, $v_i$ one of ten rice varieties, $a_i$ recorded plant age in days, and $g_i$ a similarity-component identifier.

The competition input comprised 10,407 labelled observations. The audit identified 74 redundant exact copies, leaving 10,333 retained photographs. Exact duplicates were identified using SHA-256; perceptually similar pairs were identified using DCT-based perceptual hashes at Hamming distance at most four (DA02–DA03). For binary fingerprints $b_i,b_j$ of equal length,

$$d_H(b_i,b_j)=\sum_{\ell}\mathbf 1[b_{i\ell}\ne b_{j\ell}].$$

An undirected graph connects candidate pairs. Connected components, including isolated vertices, constitute the partitioning units. All members of a component are assigned to the same partition; this also prevents chains of candidate edges from crossing partitions. The reported graph has 2,829 edges and 8,461 components. Twenty-three components contain multiple reference labels; the audit retained their original labels. These components are operational similarity groups, not confirmed physical specimens.

DA04.2 records 200 candidate component allocations generated using seed 42, targeting 70/15/15 by component count and selecting the allocation with the lowest combined mean squared relative class-count and image-proportion error. The precise objective implementation must be cited from its original allocation code before a more detailed algebraic description is asserted. The frozen S01 manifest contains 7,207 training, 1,556 validation and 1,570 test images. Every class appears in each partition. All subsequent runs verify the manifest SHA-256 and group isolation. The original labelled test partition is reserved for the locked V05 comparison.

## 2. Image preprocessing and perception

Photographs are converted to RGB, resized to 224 by 224 pixels and converted to floating-point tensors. For channel $c$, the transformation is

$$\widetilde x_{cij}=(x_{cij}/255-\mu_c)/s_c,$$

where $\mu=(0.485,0.456,0.406)$ and $s=(0.229,0.224,0.225)$; this expression assumes $x$ is the original eight-bit pixel array after resizing. E01–E03 apply random horizontal reflection and rotation within ten degrees during training only. E04 uses deterministic preprocessing for cached embeddings.

An illustrative discrete convolutional layer, expressed as the cross-correlation used by conventional CNN implementations, is

$$u_{oij}=b_o+\sum_{c,r,s}W_{ocrs}x_{c,i+r,j+s}.$$

Stride, padding and dilation determine the actual indexing. For a dense $k\times k$ convolution, ignoring biases, the weight count is $k^2 C_{\rm in}C_{\rm out}$. Depthwise convolution with multiplier one followed by a pointwise convolution has $k^2 C_{\rm in}+C_{\rm in}C_{\rm out}$ weights. These formulas explain a component of MobileNetV2's efficiency, not the complete network cost (SAND18).

Write the shared representation as $h=f_\theta(x)$. In E02 and E03 a dropout-transformed representation $\widetilde h$ feeds linear disease, variety and age heads:

$$z^d=W_d\widetilde h+b_d,\quad z^v=W_v\widetilde h+b_v,\quad \widehat a^*=w_a^\top\widetilde h+b_a.$$

E01 has only a disease output. E04 uses the fixed 384-dimensional DINOv2 ViT-S/14 embedding and three trainable linear heads with dropout probability 0.2. Its encoder is in evaluation mode and its parameters are frozen. The architecture and pretraining sources are SAND18, TAN21 and OQUAB24 in RD02. The project uses these pretrained models rather than recreating their original architecture-search or self-supervised pretraining procedures.

## 3. Learning objective and training protocol

For a categorical logit vector $z$, the model distribution is

$$p_k(z)=\frac{\exp(z_k)}{\sum_j\exp(z_j)}.$$

The unweighted categorical cross-entropy for a minibatch of size $B$ is

$$\mathcal L_{\rm CE}(z,y)=-B^{-1}\sum_{i=1}^{B}\log p_{y_i}(z_i).$$

For age regression, training-only statistics define

$$\mu_a=N_{\rm tr}^{-1}\sum_{i\in{\rm tr}}a_i,\quad
\sigma_a^2=N_{\rm tr}^{-1}\sum_{i\in{\rm tr}}(a_i-\mu_a)^2,\quad
a_i^*=(a_i-\mu_a)/\sigma_a.$$

The multi-task objective used by E02–E04 is

$$\mathcal L=\mathcal L_d+0.2\mathcal L_v+
0.2 B^{-1}\sum_{i=1}^B(\widehat a_i^*-a_i^*)^2.$$

E01 minimises $\mathcal L_d$ alone. For shared trainable parameters, the gradient is the weighted sum of the three loss gradients. Age predictions are transformed back to days using $\widehat a=\mu_a+\sigma_a\widehat a^*$, and evaluated by mean absolute error in days. Thus the standardised squared training loss and the reported age error are distinct quantities. The coefficients 0.2 are experimental choices, not inferred optimal task weights (CAR97).

AdamW (LH19) updates trainable parameters using gradient-moment estimates and decoupled weight decay. In simplified notation, with bias-corrected first and second moments $\widehat m_t,\widehat v_t$,

$$\theta_{t+1}=(1-\eta\gamma)\theta_t-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.$$

The scripts specify learning rate $\eta$ and use the optimiser's default weight decay 0.01; other AdamW defaults are governed by the recorded software version.

| Configuration | Representation | Updated parameters | Learning rate | Augmentation |
|---|---|---|---:|---|
| E01 | MobileNetV2, ImageNet V2 | Entire network | 0.0001 | Flip, rotation |
| E02 | MobileNetV2, ImageNet V2 | Entire network | 0.0001 | Flip, rotation |
| E03 | EfficientNetV2-S, ImageNet V1 | Entire network | 0.0001 | Flip, rotation |
| E04 | DINOv2 ViT-S/14 | Linear heads only | 0.001 | None |

The original four configurations use seed 42, batch size 32 and 15 epochs. The selected checkpoint is the first epoch attaining the maximum validation disease macro-F1. E02 versus E01 compares multi-task supervision within the MobileNetV2 configuration; E03 versus E02 compares complete pretrained configurations, not architecture alone. E04 is an exploratory frozen-representation probe with a different training protocol. V04's additional seeds 43 and 44 for E02/E03 have been specified but not executed.

## 4. Classification, calibration and abstention

For a confusion matrix $C$ with rows indexed by reference class and columns by predicted class,

$$\mathrm{Acc}=\frac{\sum_k C_{kk}}{N},\qquad
F_{1,k}=\frac{2TP_k}{2TP_k+FP_k+FN_k},\qquad
F_{1,\mathrm{macro}}=\frac{1}{10}\sum_{k=1}^{10}F_{1,k}.$$

Zero-denominator class F1 is assigned zero in the implementation. Variety is evaluated with accuracy and macro-F1; age with mean absolute error. The majority variety and median age estimated from training data provide simple auxiliary baselines.

Temperature scaling (GUO17) defines $p_{ik}(T)=\operatorname{softmax}(z_i/T)_k$ with $T>0$. The diagnostic scripts minimise validation negative log-likelihood over $\log T$ with $0.05\le T\le20$:

$$\mathrm{NLL}(T)=-N^{-1}\sum_i\log p_{i,y_i}(T).$$

Positive scaling preserves logit ordering; the predicted class is unchanged apart from numerical tie effects. The multiclass Brier score and 15-bin equal-width expected calibration error are

$$\mathrm{BS}=N^{-1}\sum_i\sum_k(p_{ik}-\mathbf 1[y_i=k])^2,$$

$$\mathrm{ECE}=\sum_{b=1}^{15}\frac{|I_b|}{N}
|\mathrm{acc}(I_b)-\mathrm{conf}(I_b)|.$$

Here $I_b$ contains examples whose maximum class probability falls in the corresponding bin; empty bins contribute zero. Brier score uses the sum over classes, not the class-averaged convention. Temperature fitting and its initial assessment use the model-selection validation partition, so these calibration summaries are exploratory.

Selective classification (GEI17) accepts prediction $i$ if $q_i=\max_k p_{ik}\ge\tau$. At threshold $\tau$,

$$\mathrm{coverage}=\frac{1}{N}\sum_i\mathbf 1[q_i\ge\tau],\qquad
\mathrm{risk}=\frac{\sum_i\mathbf 1[q_i\ge\tau]\mathbf 1[\widehat y_i\ne y_i]}{\sum_i\mathbf 1[q_i\ge\tau]}.$$

Risk is undefined for zero accepted examples; accepted accuracy is one minus risk. The application provisionally uses $\tau=0.90$ and withholds auxiliary estimates upon deferral. Disease temperature scaling does not calibrate variety or age predictions. AD02 additionally uses empirical area under the risk-coverage curve, the mean cumulative error rate over confidence-ranked prefixes. A threshold is not a guarantee of correctness under distribution shift (OVA19).

## 5. Paired statistical comparison

E02 and E03 are evaluated on identical images. Align predictions by image identifier and confirm the reference labels. Let $C_{mg}$ be the confusion matrix for model $m$ in validation similarity group $g$. For each bootstrap draw, sample all 1,269 group identifiers with replacement and denote their multiplicities by $W_g$. Compute

$$C_m^*=\sum_gW_g C_{mg},\qquad
\Delta^*=M(C_{\rm E03}^*)-M(C_{\rm E02}^*),$$

where $M$ is accuracy or macro-F1. Using common weights for both models preserves pairing. The percentile interval takes the empirical 2.5th and 97.5th percentiles over 10,000 draws. The RD01 rerun fixes sorted group order and seed 42; its intervals and the earlier V03 intervals are retained separately rather than treating the endpoints as exactly reproduced (FW07). These intervals describe validation-sample variability under a similarity-group resampling assumption, not training-seed or site variability. The planned replication analysis will report all three seeds per model, mean, sample standard deviation and paired differences; three seeds permit only a preliminary variability assessment.

## 6. Metadata evidence acquisition

AD01 estimates a joint likelihood table from training observations. Age is binned at 51, 61 and 71 days. For a joint age-bin/variety cell $m$ and disease $y$, add-one smoothing gives

$$\widehat P(m\mid y)=\frac{n_{ym}+1}{n_y+K},$$

where $K$ is the number of joint cells. Marginalisation gives the likelihood for the first requested attribute; conditioning on that answer gives the likelihood for a second attribute. AD01 starts with temperature-scaled image probabilities, requests recorded metadata when confidence is below 0.90, and stops at acceptance or two questions. Fixed, random and information-gain question-order policies are compared.

If the metadata were conditionally independent of the photograph given disease, the update would be $p'_y\propto p_yP(m\mid y)$. Because image features also contain information about variety and age, this assumption is questionable. AD02 tests tempered fusion instead:

$$p'_y=\frac{p_yP(m\mid y)^\lambda}{\sum_j p_jP(m\mid j)^\lambda},\quad 0\le\lambda\le1.$$

Five similarity-group folds separate temperature and weight fitting from fold-level evaluation. Both metadata attributes are requested for low-confidence images in this experiment. This differs from the sequential AD01 protocol. The weight is an empirical adjustment, not a proof of conditional independence. Recorded metadata acts as an oracle answer; actual farmer response accuracy and availability remain unmeasured. The original encoder selection used all validation examples.

## 7. Sequential observation decision model

AD04–AD05 formulate a finite-horizon decision problem in which the state comprises a disease belief $p$, available observation actions $A$ and remaining observation budget $h$. A row-stochastic observation channel $C_a(y,o)$ represents the probability of outcome $o$ under disease $y$ and action $a$.

$$w_o=\sum_y p_y C_a(y,o),\qquad p'_y=\frac{p_y C_a(y,o)}{w_o}\quad(w_o>0).$$

For Shannon entropy $H(p)=-\sum_y p_y\log_2p_y$, expected information gain is

$$IG(a)=H(p)-\sum_o w_oH(p')=I(Y;O\mid a).$$

The loss of a wrong accepted diagnosis is normalised to one, correct acceptance to zero, and deferral to $d$. Under this loss convention, the terminal decision risk is

$$R(p)=\min\{1-\max_y p_y,d\}.$$

With observation costs $c_a>0$, finite-horizon dynamic programming yields

$$V_0(p,A)=R(p),$$
$$V_h(p,A)=\min\left\{R(p),\min_{a\in A}\left[c_a+\sum_o w_oV_{h-1}(p',A\setminus\{a\})\right]\right\}.$$

The empty-action case has value $R(p)$. This recursion compares stopping with acquiring evidence; entropy gain alone need not minimise diagnostic loss. The stated channel update assumes conditional independence across observations given disease and action. AD05 tests the mathematical implementation by exact enumeration in synthetic probability trees; the assumed channel probabilities and costs are not fitted agricultural measurements. The methodological foundation is established information theory and cost-sensitive acquisition (Shannon; JAN19; Huan et al., RD02).

AD07 replaces independent joint channels with a mixture of the product of marginal channels and a shared-uniform coupling, with mixture weight $\rho$. Each marginal is first perturbed towards a uniform outcome distribution with weight $\varepsilon$. This preserves the chosen perturbed marginals but changes their dependence. Planning under an assumed joint distribution and evaluating under the actual synthetic joint distribution reveals sensitivity to misspecification. Neither $\rho$ nor $\varepsilon$ is a measured field parameter.

## 8. Engineering measurements and evaluation boundary

AP02 measures FP32 batch-one CPU inference with matched synthetic inputs, five warm-ups and thirty timing pairs per configuration, on a documented virtual Xeon environment. Forward-pass latency excludes image preparation; pipeline latency includes image decoding, preprocessing and calibrated screening, but excludes HTTP and network transport. Peak process RSS includes runtime overhead. These are environment-specific engineering measurements.

V05 defines a reserved test comparison using the original seed-42 E02/E03 checkpoints and fixed temperatures and threshold. External evaluation retains all ten model outputs even where only four reference classes occur. AD08 defines eligibility and evaluation requirements for real linked observations. None of these three outstanding empirical evaluations has been completed. The current application exposes calibrated image-only screening; the sequential acquisition policy remains a research prototype.

## Implementation traceability

- DA04.2 and DA04.3: allocation and manifest freeze.
- E01 training blob 152d1af3a775078d1c280b27759b1fddc9ea7fa3.
- E02 training blob 2c84f94dc0b380615e507301bedcd4ae93d3deb7.
- E03 training blob 20510cc025f78827df4894c4bcd13e7b70da82cd.
- E04 training blob fd98a386762080771a5c1b01237e72d899bee358.
- E01–E03 validation_diagnostics.py and E04 integrated diagnostics: probability metrics and checkpoint validation.
- V03/RD01: paired resampling; V04/V05: planned repetition and locked evaluation.
- AD01, AD02, AD04–AD05, AD07, AD08: evidence acquisition and simulation methods.
- AP01–AP03: application and computational verification.

**Remaining methods review:** confirm the original allocation objective implementation, verify bibliography against the underlying primary papers when drafting the final citations, reconcile preprocessing differences between application and original experiment (EXIF handling), and obtain applicable data-use permissions. This is a working chapter for student review, not a final submitted manuscript. No new model inference, GPU training or test access was performed in RD03.
