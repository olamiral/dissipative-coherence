# Egbert & Barandiaran (2011) model, with a cost of movement

Run: `python3 run_kernel.py`, `python3 run_agents.py`, `python3 run_robust.py`, `python3 depletion.py`, `python3 figs.py` (Python 3, numpy, matplotlib). About fifteen minutes in total; depletion.py takes most of it.

**From the paper:** the reaction 2A + F ⇌ 3A with k_f = 1.0, k_b = 0.45, k_d = 1.0; dA/dt = −k_b A³/6 + k_f F A²/2 − k_d A; the run-and-tumble rule (tumble when A fell since the previous iteration, new direction uniform in [0, 2π], a tumble blocks tumbling for 5 iterations); the perfect gradient climber. Check: at F = 1.4 the code gives fixed points A = 1.76 and 7.57 (paper: ≈1.8 and ≈7.5) and a bifurcation at F = 1.095 (paper: ≈1.1).

**Not in the paper, chosen here:** the food field F(d) = 1.4·exp(−d²/2) (peak 1.4 as in the paper's Fig. 3, width 1); speed k = 0.2 (0.1 and 0.4 also run); time step 0.001 for the climber and 0.05 per iteration for run-and-tumble; agents start with A = 3; runs last 200 time units; an agent is dead when A ≤ 0.001.

Reasons for these choices are given in the walkthrough note that accompanies this example.

**Our addition:** moving costs c per unit distance, taken from A: dA/dt = f(A, F) − c·k while moving. c = 0 is the paper's model.

**Kernel (`run_kernel.py`):** for each distance d, the smallest A from which the climber, heading straight for the peak and stopping once staying is safe, survives. Outside the viable region A is falling, so full speed towards the peak is the best policy and this threshold is the edge of the kernel. A is capped at 7.57, the largest value an agent can sustain.

**Robustness (`run_robust.py`):** a cost growing with speed (rate q·v², best speed at each moment), a cost per tumble, and vulnerability in the normalised coordinates of Egbert & Pérez-Mercader (2018), with the scaling taken from the boundary of the free model.

**Depletion (`depletion.py`):** food is removed from a small patch around the agent in proportion to what its metabolism uses (factor 0.002) and regrows at rate 0.05. Run on a uniform field (F = 1.4 everywhere, wrap-around edges) and on the hill. Output: `depletion.json`.
