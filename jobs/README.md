# Colab job definitions

Each `launch_<x>.py` is the exact job a Colab result set came from. It runs on the VM and calls
`launch(tag, script)` from `launch_common.py` (in the local, untracked `tools/colab/remote/`;
see `tools/colab/COLAB.md`). Start a job with:

    sh tools/colab/remote/ssh_run.sh NAME GPU launch_<x>.py results/colab/<date>-<tag> "PURPOSE"

| Job | Result set |
|---|---|
| launch_smoke.py | results/colab/2026-12-07-smoke |
| launch_bench.py | results/colab/2026-12-07-bench-t4 (failed: data download), results/colab/2026-12-07-bench-t4-r2 |
| launch_seedvar.py | results/colab/2026-12-07-seedvar-t4 |

These files were added in a later commit than the runs (they were in the untracked tools
directory at first). Each result set's environment file records the code commit it ran.
