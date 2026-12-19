# Colab job definitions

Each `launch_<x>.py` is the exact job a Colab result set came from. It runs on the VM and calls
`launch(tag, script)` from `launch_common.py`. The driver that ran them lived in a local,
untracked `tools/colab/` and has since been extracted into a separate, generalised tool
(colab-jobs; not published at the time of writing). Start a job with:

    sh tools/colab/remote/ssh_run.sh NAME GPU launch_<x>.py results/colab/<date>-<tag> "PURPOSE"

| Job | Result set |
|---|---|
| launch_smoke.py | results/colab/2026-12-07-smoke |
| launch_bench.py | results/colab/2026-12-07-bench-t4 (failed: data download), results/colab/2026-12-07-bench-t4-r2 |
| launch_seedvar.py | results/colab/2026-12-07-seedvar-t4 |
| launch_screen_s{0,1,2}.py | results/colab/2026-12-07-screen-t4-s{0,1,2} |
| launch_screen_s0rest.py | results/colab/2026-12-08-screen-t4-s0rest (finishes seed 0) |
| launch_controls.py | results/colab/2026-12-08-controls-t4 (E00o, E02r, E02t) |
| launch_strong.py | results/colab/2026-12-08-strong-t4 (E00 seed 0 = the pilot) |
| launch_strongpilot.py | results/colab/2026-12-08-strongpilot-t4 |
| launch_strong_more.py | results/colab/2026-12-08-strong-more-t4 (E00/E02 seeds 3-5, saves model.pt) |
| launch_corrupt.py | results/colab/2026-12-08-corrupt-t4 (CIFAR-100-C on the strong_more models; needs EXTRA=work/models_strong_more.tar) |
| launch_e14.py | results/colab/2026-12-08-e14-t4 (E14 screen, filter shift, corruption eval; needs EXTRA=work/models_strong_more.tar) |
| launch_ctrl14.py | results/colab/2026-12-09-ctrl14-t4 (E02e/E14m controls, E14r strong, E02 channel swap, corruption eval; needs EXTRA=work/models_strong_more.tar) |
| launch_why.py | results/colab/2026-12-09-why-t4 (§19.20: E02er/E02et/E02en/E02e14/E07c, E02e at 100%, evidence swap on E14/E02e/E02en/E02e14, corruption eval; needs EXTRA="work/models_strong_more.tar work/models_ctrl.tar") |
| launch_stemnorm.py | results/colab/2026-12-09-stemnorm-t4 (§19.22: E07c0/E07ci/E07cn, stem level-shift check on E07c/E07c0; needs EXTRA=work/models_e07c.tar; session lost in a laptop crash, E07cn did not train) |
| launch_stemnorm2.py | results/colab/2026-12-13-stemnorm2-t4 (§19.23 rerun; needs EXTRA=work/models_e07c.tar) |
| launch_bnstat.py | results/colab/2026-12-19-bnstat-t4 (first attempt -fail1: download killed by the stall watchdog; §19.25: BatchNorm models evaluated with per-image and per-batch statistics; needs EXTRA=work/models_bnstat.tar) |

`launch_screen_s<N>.py` are symlinks to `launch_screen.py`, which reads the seed from its own
file name (scp copies the target's content under the link's name).

These files were added in a later commit than the runs (they were in the untracked tools
directory at first). Each result set's environment file records the code commit it ran.
