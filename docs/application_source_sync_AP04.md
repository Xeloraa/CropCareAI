# AP04 — Source preservation and partial repository synchronisation

2026-12-16. Inspected AP03 ZIP and offline research packages in local runtime. Created CropCare_AP04_Source_Sync.zip, 53 entries (50 payload files + manifest, synchronization utility and README), 711637 bytes, SHA-256 d08003d3b6e625d4fa7c065cf8e2d29549d2242fd7e40049c652dbfb10ef25b0. ZIP CRC passed. Payload comprises 34 original AP03 application/evidence files and 16 offline research/benchmark files; 874602 uncompressed payload bytes. Each payload entry has SHA-256 and Git blob SHA-1. No trained checkpoint weights, raw prediction logits, datasets or observation databases are included.

Seven exact source files transferred to private repository at application/ap03/ without modifying existing experiment paths:

| File | Git blob SHA-1 |
|---|---|
| model.py | 3c76b847bfe42e12135563b1eb210ecba804ee43 |
| calibrated.py | 6d7ea56c5992cd97d36865527c5172a6fe0215d7 |
| requirements.txt | 4d26c717faa5c8e44b3c347f7bb75a233d2213d2 |
| app.py | 73f06c6cc04566c61a90f9a2a2fcf8093629ca6a |
| weather.py | b2b2593fb4902249ec0092a0ebeb756197229a6a |
| .gitignore | ec6a8836470efaf88e28330a370f7ed8821798ec |
| directory.json | fe51488c7066f6687ef680d6bfaa4f7768ef205c |

All seven remote file contents read back at their creation commits and their returned Git blob hashes compared successfully against the local manifest. Last source commit 50cd5a1c759a1d9fb14d761e9419fae0d9699a3a. Remote source is incomplete: static UI/assets, remaining application modules, tests, evidence, and offline research code have not been transferred. The repository connector accepts explicit content, not direct local archive upload; the remaining 43 files are preserved in the source package. Use complete local payload to execute application, not incomplete remote folder.

Synchronization script validates payload SHA-256, checks local Git root, skips identical destinations, rejects existing conflicting files or symlink paths, and defaults to dry run. Explicit --apply writes only missing files without staging, committing or pushing. Tested using isolated temporary Git repositories: dry run created no files; seven identical files skipped and 43 copied; repeat execution skipped all 50; conflicting model.py rejected and preserved. No real repository clone was modified by the utility. Existing research log and model scripts remain separate. Decisions: versioned source paths, no overwrites, no weights in Git. Further repository transfer pending. No fresh model training, inference, held-out evaluation or Kaggle action. Next offline checkpoint: external validation acquisition/protocol and reproducibility evidence inventory; linked-view dataset and four replication runs remain open.
