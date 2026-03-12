# Propagation of PSHA Epistemic Uncertainty via Adaptive Importance Sampling

A Python-based computational framework for performing **Probabilistic Seismic Hazard Analysis (PSHA)** with a focus on quantifying epistemic uncertainty. It includes tools for traditional Monte Carlo simulations, logic-tree approximations, and Gaussian Population Monte Carlo Importance Sampling (G-PMC AIS) proposed in Houng et al. (2026).

---

## Structure

* **`include_settings.py`**: Configuration file. Defines seismic source geometry, magnitude-frequency distributions (MagProb), Ground Motion Models (GMM), and epistemic uncertainty distributions (e.g., $b$-value, $M_{max}$, and GMM residuals).
* **`run_GPMC_AIS.py`**: Runs the **Gaussian Population Monte Carlo Importance Sampling (G-PMC AIS)** to get mean and fractile hazards
* **`run_MC.py`**: Executes a standard **Monte Carlo (MC)** simulation
* **`run_LT_KB83_three.py`**: Runs the **Three-point approximation Logic-tree**
* **`run_LT_MR83_five.py`**: Runs the **Five-point approximation Logic-tree**
* **`plot_fractile.py`**: A visualization script that compares G-PMC AIS results against the MC, and LT3, and LT5 benchmarks


## Reference

Houng, S.E., Ceferino, L. and Abrahamson, N. (2026), Fast Propagation of Epistemic Uncertainty in Seismic Hazard via Adaptive Importance Sampling, doi.org/10.31224/5133.