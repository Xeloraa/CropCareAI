# V05D — Held-out evaluation (operator-reported)

16 December 2026. Operator supplied successful console output, returncode=0, following recovery of both original seed42 checkpoints by matching their SHA-256 hashes against the frozen registry. Kaggle had extracted the uploaded ZIPs; checkpoint-only ZIPs were reconstructed without retraining. Earlier failures were syntax or preflight failures, before inference, according to console evidence.

Reported manifest digest 404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4, lock digest e56294826f37c1bc2da0531536077e2d9679d778d40723c3b1651f09ad83b8ed, original E02/E03 checkpoint digests and fixed temperatures match V05 protocol. 1570 images, 1269 similarity groups, paired bootstrap 10000 draws seed 4205.

| Metric | E02 | E03 |
|---|---:|---:|
| Accuracy | .9528662420382166 | .9636942675159236 |
| Macro-F1 | .9498411375123057 | .9610786711029868 |
| Calibrated NLL | .1541582969964309 | .16397606032840126 |
| Calibrated Brier | .0725285037565234 | .06080994100391481 |
| Calibrated ECE | .011174329729073017 | .009939743289922816 |
| Coverage at .90 | .8796178343949045 | .9420382165605096 |
| Correct accepted | 1366 | 1453 |
| Incorrect accepted | 15 | 26 |
| Accepted accuracy | .9891383055756698 | .982420554428668 |
| Calibrated AURC | .003908176836364427 | .010520847269759508 |
| Variety accuracy | .9815286624203822 | .9904458598726115 |
| Age MAE days | 2.272767727749947 | 1.4845879433962976 |

Primary endpoint E03 minus E02 macro-F1 .011237533590681137, reported 95% percentile interval [.0013011378348316703,.021642045773994405]. Accuracy difference .010828025477707004, interval [.0019958755349287595,.0195586374215214]. E03 improves classification and coverage but has worse accepted accuracy, NLL and AURC; no universal dominance. At the fixed threshold E03 accepts 98 additional images, with net 87 additional correct and 11 additional incorrect accepted predictions (aggregate differences, not individual transitions). No tuning or checkpoint selection from test results. Same-source holdout does not establish cross-site or linked-observation efficacy.

Reported backup SHA-256 3260063e83766a1b434ce59385267b4596ef157d36acafd5007b13133288b93e. Full ZIP and saved logits not yet received, so V05E independent verification remains pending. Preserve original run; do not rerun.