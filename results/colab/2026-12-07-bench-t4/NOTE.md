# Failed run: 2026-12-07 Stage 0b benchmark on T4 (1.07 units)

Nothing was measured. The CIFAR-100 download from www.cs.toronto.edu ran at ~90 kB/s
(169 MB, ~30 min). The data step hit its 900 s cap, then every training step tried the download
again and hit its own cap, until the driver's 50-minute cap ended the run. The session was
stopped correctly. The fix (commit 5feea73) uses the Hugging Face parquet mirror (~50 MB/s), and
the launcher now aborts when the data step fails. The rerun is results/colab/2026-12-07-bench-t4-r2.
