# Colab compute-unit ledger

One row per Colab session, appended by `tools/colab/remote/ssh_run.sh` when it stops the session
(manual sessions: add a row by hand). "Before" and "after" are `colab usage` balances; the after
figure can lag billing by a few minutes, so a gap between one row's "after" and the next row's
"before" is late billing for the earlier session, not a leak (unless a session was left running:
check `colab sessions`).

| When (local) | Session | Runtime | Wall | Before | After | Spent | Status | Purpose |
|---|---|---|---|---:|---:|---:|---|---|
| 2026-12-07 06:20 | (none) | - | - | 600.00 | 600.00 | 0.00 | opening balance | ledger started; no sessions running |
| 2026-12-07 06:21 | shv-smoke | cpu | 1 min | 600.00 | 600.00 | 0.00 | copy failed | tooling round-trip test (CPU) |
| 2026-12-07 06:22 | shv-probe | cpu | 2 min | 600.00 | ? | ~0 | ssh 403 x6, stopped | manual: ssh readiness probe (403 persisted 90 s) |
| 2026-12-07 06:35 | shv-smoke | cpu | 1 min | 600.00 | 600.00 | 0.00 | copy failed | tooling round-trip test after re-auth (CPU) |
| 2026-12-07 06:37 | shv-smoke | cpu | 2 min | 600.00 | 600.00 | 0.00 | EXIT=0 | tooling round-trip test, CLI 0.8.1 (CPU) |
| 2026-12-07 07:48 | shv-bench | T4 | 54 min | 600.00 | 598.93 | 1.07 | cap reached | Stage 0b: per-variant throughput + E00 5-epoch learning check (T4) |
| 2026-12-07 08:05 | shv-bench2 | T4 | 12 min | 598.93 | 598.68 | 0.25 | EXIT=0 | Stage 0b retry (HF data mirror): throughput per variant + E00 5-epoch check (T4) |
| 2026-12-07 08:50 | shv-seedvar | T4 | 44 min | 598.68 | 597.88 | 0.80 | EXIT=0 | Stage 1a: E00 seed variance, 3 seeds x (100% 30ep, 10% matched steps, 10% 30ep) (T4) |
| 2026-12-07 08:56 | (none) | - | - | 597.88 | 597.77 | 0.11 | reconciliation | late billing for shv-seedvar; no sessions running. Night total 600.00 -> 597.77 = 2.23 units |
| 2026-12-07 22:10 | shv-screen-s1 | T4 | 1 min | 597.65 | 597.65 | 0.00 | session not created | Stage 1 screen, seed 1 (overlaps s0/s2: spend shared) |
| 2026-12-07 22:11 | shv-screen-s2 | T4 | 1 min | 597.65 | 597.65 | 0.00 | session not created | Stage 1 screen, seed 2 (overlaps s0/s1: spend shared) |
| 2026-12-08 03:31 | shv-screen-s0 | T4 | 331 min | 597.77 | 596.11 | 1.66 | interrupted | Stage 1 screen, seed 0 (6 variants x 3 protocols, reflect pad) |
| 2026-12-08 05:49 | shv-screen-s1 | T4 | 138 min | 596.11 | 593.16 | 2.95 | EXIT=0 | Stage 1 screen, seed 1 (6 variants x 3 protocols, reflect pad) |
| 2026-12-08 08:17 | shv-screen-s2 | T4 | 149 min | 593.16 | 589.97 | 3.19 | EXIT=0 | Stage 1 screen, seed 2 (6 variants x 3 protocols, reflect pad) |
| 2026-12-08 10:05 | shv-screen-s0rest | T4 | 108 min | 589.97 | 587.71 | 2.26 | EXIT=0 | Stage 1 screen, seed 0 remainder (first s0 session lost to local sleep) |
| 2026-12-08 11:29 | shv-controls | T4 | 84 min | 587.71 | 585.84 | 1.87 | EXIT=0 | Stage 1 controls E00o/E02r/E02t, 3 seeds |
| 2026-12-08 11:45 | shv-strongpilot | T4 | 17 min | 585.84 | 585.80 | 0.04 | EXIT=0 | Strong-recipe E00 pilot (10% curve + 100% 30ep) |
| 2026-12-08 16:21 | shv-strong | T4 | 126 min | 585.69 | 582.99 | 2.70 | EXIT=0 | Strong-recipe arm, 10% data, E00/E02/E02r/E03 x 3 seeds |
| 2026-12-08 17:10 | shv-strongmore | T4 | 43 min | 582.99 | 582.08 | 0.91 | EXIT=0 | Strong arm extra seeds 3-5, E00/E02, save weights |
| 2026-12-08 20:39 | shv-corrupt | T4 | 26 min | 582.08 | 581.64 | 0.44 | EXIT=0 | CIFAR-100-C on strong E00/E02 seeds 3-5 (H2) |
| 2026-12-08 23:32 | shv-e14 | T4 | 132 min | 581.53 | 578.72 | 2.81 | EXIT=0 | E14 screen + filter shift + corruption eval |
| 2026-12-09 02:37 | shv-ctrl14 | T4 | 100 min | 578.72 | 576.62 | 2.10 | EXIT=0 | E02e/E14m controls, E14r strong, E02 channel swap, corruption eval |
| 2026-12-09 07:50 | shv-why | T4 | 217 min | 576.62 | 571.90 | 4.72 | EXIT=0 | §19.20 why-placement/what-E02e session |
| 2026-12-09 08:02 | shv-stemnorm | T4 | ~70 min (est.) | 571.90 | 570.77 | 1.13 | DRIVER LOST | §19.22 stem norm; laptop crashed ~08:34, session reclaimed by Colab; row added by hand 2026-12-13 |
| 2026-12-13 13:08 | shv-stemnorm2 | T4 | 106 min | 570.77 | 568.53 | 2.24 | EXIT=0 | §19.23 stemnorm rerun: E07cn fixed, strong E07c0/ci/cn s3-5, CIFAR-100-C, stemrel |
| 2026-12-19 03:55 | shv-bnstat | T4 | 18 min | 568.38 | 568.04 | 0.34 | EXIT=1 | §19.25 BatchNorm per-image/per-batch statistics at eval, E07c/E02et s3-5 |
| 2026-12-19 04:35 | shv-bnstat2 | T4 | 39 min | 568.04 | 567.19 | 0.85 | EXIT=0 | §19.25 rerun (download in background): BatchNorm per-image/per-batch stats at eval, E07c/E02et s3-5 |
