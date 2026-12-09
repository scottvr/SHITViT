# Archived scratch scripts

One-off scripts written while exploring, kept for reference, negative results included. Each
starts with an `ARCHIVED` comment: date, what it measured, where the result went, and anything
that has since changed underneath it. They are not maintained and may not run against the
current code without small changes.

| Script | What it was for |
|---|---|
| edge_outliers.py | Filter-channel outliers under each augmentation (§19.4, §19.7 tables); the strong column used the rejected resampling version until 2026-12-08 |
| padcheck.py | First zero-pad vs reflect-pad artefact check (superseded by edge_outliers.py) |
| e08_overfit.py | E08's slow start with a shared projection (§19.2.8) |
| strong_sd_shift.py | Per-channel SD shift under each augmentation; rejected resampling (§19.7) |
| quick_paired_buggy.py | Paired diffs keyed on directory names: silently mixed zero-pad runs in (lesson; see paired.py) |
| pick_budget.py | Mechanical 10% step-budget rule; does not reproduce 2,500 (negative result) |

A trick not saved as a file: to check what a Colab job will run without a VM, put a stub
`launch_common.py` containing `def launch(tag, s): print(tag); print(s)` next to a copy of the
launcher and run it locally; it prints the generated shell script.
- `strong_arm_check.py` (2026-12-08): strong-arm curves, last-5-eval paired diffs and per-example E02/E00 counts behind §19.11.
- `corrupt_profile.py` (2026-12-08): per-corruption, per-group and per-severity E02-E00 profile behind §19.14.
- `e14_shift_analysis.py` (2026-12-08): filter-shift correlation (§19.15) and E14 corruption comparisons behind §19.17.
- `ctrl14_analysis.py` (2026-12-09): E02e/E14m/E14r paired differences, corruption table and the E02 channel-swap summary behind §19.19.
- `why_analysis.py` (2026-12-09): the §19.20 session (new variants, E02e at 100%, evidence swap on E14/E02e/E02en/E02e14) behind §19.21.
