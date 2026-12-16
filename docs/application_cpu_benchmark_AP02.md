# AP02 — Local CPU efficiency benchmark

Executed locally 2026-12-16 using AP01 application source and exact E02/E03 original backup ZIPs. AP01 loader verified checkpoint digests and strict state loading. Intel Xeon Platinum 8573C virtual CPU, cgroup quota four CPU equivalents; PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu. FP32, batch 1, one or two intra-op threads, one inter-op thread. Independent subprocess per configuration. Five deterministic synthetic 640x480 JPEGs (seed 42), five warmups and 30 paired timing measurements per configuration. Forward timing uses prepared 224x224 tensors; pipeline includes JPEG decode, EXIF/RGB conversion, resize/normalization, model and calibrated output screening, excludes HTTP, serialization, upload and network. No agricultural images or test predictions. First combined execution timed out after three completed configurations; E03 two-thread configuration completed separately with same protocol. All four completed records include raw timing samples.

| Model | Threads | Forward median ms | Forward p95 ms | Pipeline median ms | Pipeline p95 ms | Peak process RSS MiB | Load ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| E02 | 1 | 23.4861 | 30.9763 | 32.4944 | 47.2125 | 362.2852 | 203.2590 |
| E03 | 1 | 120.9070 | 140.2913 | 130.2801 | 166.6423 | 556.9375 | 1512.8879 |
| E02 | 2 | 25.9658 | 56.9911 | 32.3540 | 67.4684 | 366.7773 | 306.0598 |
| E03 | 2 | 106.5792 | 139.3219 | 110.5807 | 162.6954 | 556.9531 | 1713.6017 |

E02 parameters 2,250,773, FP32 parameter bytes 9,003,092, buffers 136,864, serialized checkpoint 9,219,895 bytes. E03 parameters 20,204,389, parameter bytes 80,817,556, buffers 616,368, checkpoint 81,631,507 bytes. E03 has 8.98x parameters and E02 single-thread median forward is 5.15x faster; full pipeline about 4.01x faster. RSS includes imports, load and inference, not isolated model/activation RAM. Latency and load times are environment-specific and not validated on phones; thread-count effect should not be generalized from a single process per configuration. No power measurement.

Provisional deployment profiles: E02 lightweight and E03 higher observed validation performance. Both remain research screening candidates. Replication, external evaluation, final held-out evaluation and device-specific measurements remain pending. Deliverable CropCare_AP02_CPU_Benchmark.zip: script, raw results and instructions, ZIP CRC passed; source delivered in conversation, not merged. Next offline work: browser/API end-to-end verification and source preservation; no new GPU run required.