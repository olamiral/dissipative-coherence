# Worked example (Section 8)

A minimal active dissipative system. It has one regulated deviation `y`, one defence `a`, a reserve `B`, a learned model `p_hat`, an adaptive repair capacity `k`, Structural Drag `H`, and the system's own estimate `R_hat` of its margin. Every parameter is defined in `model.py` (`BASE`), and the module docstring lists every mechanism. The scenarios are in `scen.py`: `SCEN` is the design set, `HELD` an earlier test set (since used to revise the rule, so now a second development set), and `HELD2` the test run after freezing. `HELD2` re-uses the mechanisms of `HELD` at new magnitudes; it is not a blind test.

Requirements: Python 3, numpy and matplotlib. The scripts use 2 to 4 processes.

| Script | Produces | Paper |
|---|---|---|
| `run_design.py` | `design.json`: the design-set table, the loss of anticipation, and the P4 statistics | Table 2, Fig. 3 |
| `run_eval41.py {design,held,held2}` | `eval41_*.json`: the rule, the challenge test and baselines B1 and B2, per run | Table 3, §8.2 |
| `summarize41.py eval41_X.json T_pert` | per-scenario and overall summaries of an `eval41` file | Table 3, §8.2 |
| `run_latency41.py` | `latency41.json`: survival, margin and `I_pred` (memory-matched and old estimators) against Λ, and the check of Eq. 5 | Fig. 1, §8.2 |
| `run_phase.py`, `run_phase_refine.py`, `phase_analytic.py`, `analyze_phase*.py` | `phase.json`: prediction against standing repair capacity | Fig. 2, §8.2 |
| `kernel_dp.py` (with `run_kernel.py`, which takes the state snapshots and runs the rollouts) | `kernel_dp.json`: kernel membership bracketed by dynamic programming (upper) and Monte Carlo under the system's own policy (lower) | §8.2 |
| `figs.py <outdir>` | the four figures | Figs. 1–4 |

## Freezing

`FROZEN.txt` records the time and the SHA-256 hashes of `model.py`, `scen.py` and `run_eval41.py` taken before `HELD2` was run for the first time. Those files were not changed afterwards; the hashes can be checked with `sha256sum`. They certify the files, not the time at which they were recorded. (A comment in `scen.py` mentions `run_heldout.py`, the runner of the earlier test set; it is superseded by `run_eval41.py` and not included, since `scen.py` cannot be edited without changing its hash.)

## Conventions

- **Budget.** Every cost is booked when it is paid, in `R_s` and the reserve alike, so `dB/dt = R_s − E_adapt(paid) − growth` while `B > 0`. When the reserve is empty and costs still exceed income, the unpaid amount is taken from structure as damage, `y += unpaid / c_rep`.
- **Repair.** Repairing disturbance damage counts as control (`E_control`). The upkeep of repair capacity (`b_k·k`) counts as structure, but the diagnostic rule counts its rise with control, as plasticity at work, not as drag.
- **Drain.** A drain reduces harvested energy (`F_eff`). If the system senses it, it pays 0.1 per step to remove 80% of it.
- **Calibration.** `eps = R_hat − <R_s>`, both over `tau_avg = 500`. `m_C = (max(|<R_s>|, eps0) − rms(eps)) / F`.
- **Solvency.** `m_B = (B − D) / B_max`, where `D` is the largest cumulative shortfall of `dB/dt` over the last 500 steps. H2 holds when `m_B ≥ 0`.
- **Plasticity.** `m_P = (<R_s> − E_adapt) / F` when an adaptation process exists. Without one, `m_P = <R_s> / F` while adaptation is not needed and `−1` when it is (`m_A < 0` or `<R_s> < 0`).
- **Viability.** `m_V` and `m_A` are one-episode proxies under the current policy; reactive defence builds at the expected rate given the sensing probability `gamma`. `kernel_dp.py` checks them against the kernel itself, bracketed at `delta = 0.1` over 2,000 steps.
- **Diagnosis.** `diagnose()` in `model.py` is the decision tree of §7.
- **Challenge test.** At `t_e` (perturbation + 4000), 20 copies of each run face one unannounced standard episode with external help withdrawn, for 3000 steps; the run fails the test if fewer than 90% survive, or if it has already died.

Code and outputs of earlier versions are not part of this package. `figs.py` draws Figure 2 from `phase.json`: markers are the simulated grid (`fair`), the line the one-episode analytic estimate (`analytic`, from `phase_analytic.py`); `sim_boundary` (from `analyze_phase3.py`) is no longer plotted.

## Checks made after the test (not frozen)

`posthoc.py` reruns `HELD2` with the frozen code (it reproduces `eval41_held2.json` exactly) and records, for each run typed at step 2 of the rule, the frequencies of phantom and blind deficits, the mean and standard deviation of the margin error, and what a step 2 that sends ties to Type II would give; and the false alarms of B1 and B2 when recalibrated on steps 2,000–4,500 or 3,500–6,000. Output: `posthoc_held2.json`. These checks inform the text of §8.2 but are not part of the frozen test. The sensing-loss row of Table 3 comes from `eval41_held.json` (the earlier set) and was confirmed by rerunning it with the frozen code.
