# E04 archive verification and class-level review

Uploaded CropCare_E04_Backup.zip: 82,078,597 bytes; ZIP CRC check passed; all seven expected files present; 15 history rows. Head checkpoint SHA-256 73e0ef832b3946f39bb0cb93e5eb09bdf1d835a9aeb2bf836cf363d17e60f637 and frozen encoder SHA-256 71c8be410a60f728c7e2dcdbb2b6b9271a364197a771b10cc64edb48106b9758 independently computed and matched archived records. Config records S01 manifest digest, 22,056,576 frozen parameters and 8,085 trainable parameters. Source digest is recorded in config; upstream source bytes not included in archive.

Validation logits independently inspected without loading checkpoint objects: shape 1556 x 10, finite, 1556 distinct IDs; 1135 correct, macro-F1 0.6867865158927744, NLL and multiclass Brier before/after temperature scaling reproduce reported values. This verifies saved prediction evidence, not fresh model inference or independent validation of the split membership.

Class F1: bacterial leaf blight .2791, bacterial leaf streak .6522, bacterial panicle blight .8468, blast .6697, brown spot .6040, dead heart .9446, downy mildew .6161, hispa .6772, normal .8828, tungro .6954. At calibrated threshold .90, coverage .316838 and accepted accuracy .987830 (archived report); E02 accepts substantially more validation examples at similar accepted accuracy. Threshold comparisons are exploratory on the model-selection validation partition. Test remains reserved.

Uploaded E04 archive verified; persistent notebook output retention remains unverified. E03 detailed diagnostics still to be archived and inspected. All four primary configurations have completed training and calibration.
