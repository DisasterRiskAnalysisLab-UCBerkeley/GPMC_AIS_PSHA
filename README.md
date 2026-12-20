# Fast Propagation of Epistemic Uncertainty in Seismic Hazard via Adaptive Importance Sampling

## Overview

This repository provides a Python implementation of Gaussian Population Monte Carlo Adaptive Importance Sampling (G-PMC AIS) for propagating epistemic uncertainty in probabilistic seismic hazard analysis (PSHA).

The framework enables efficient estimation of mean and fractile hazard curves and sensitivity metrics without relying on conventional logic-tree discretization of continuous epistemic uncertainty distributions.

The implementation includes conventional Monte Carlo simulations and logic-tree approximations for benchmarking the proposed methodology.

Numerical experiments demonstrate computational speedups of 13–224 times relative to logic-tree methods and 123–3,775 times relative to conventional Monte Carlo methods, while maintaining coefficients of variation below 1% for mean hazard estimates and Kolmogorov–Smirnov distances below 0.05 for fractile estimates.

## Publication

Houng, S. E., Ceferino, L., & Abrahamson, N. (2026).
Fast Propagation of Epistemic Uncertainty in Seismic Hazard via Adaptive Importance Sampling.
*Bulletin of the Seismological Society of America*, 116(4), 1709–1726.

- **Published article:** https://doi.org/10.1785/0120250205
- **Preprint:** https://doi.org/10.31224/5133

## Code and Data

The Python implementation and associated example results are available directly in this repository.

### Repository Structure

- `code/`: Computational implementation and simulation scripts.
- `figs/`: Figures and visualization outputs.
- `out/`: Simulation outputs.
- `out_pmcPSHA_gmModel.pkl`: Serialized model output.
- `out_pmcPSHA_samples.csv`: Sampling output.

### Main Scripts

- `include_settings.py`: Configuration file defining seismic source geometry, magnitude-frequency distributions (MagProb), ground-motion models (GMMs), and epistemic uncertainty distributions, including the Gutenberg–Richter b-value, maximum magnitude (Mmax), and GMM residuals.
- `run_GPMC_AIS.py`: Computes mean and fractile hazards using Gaussian Population Monte Carlo Adaptive Importance Sampling.
- `run_MC.py`: Executes conventional Monte Carlo simulations for benchmarking.
- `run_LT_KB83_three.py`: Implements the three-point logic-tree approximation.
- `run_LT_MR83_five.py`: Implements the five-point logic-tree approximation.
- `plot_fractile.py`: Visualizes and compares fractile hazard estimates obtained using G-PMC AIS, conventional Monte Carlo, and the three-point and five-point logic-tree approximations.

**Original repository:** [sehoung/GPMC_AIS_PSHA](https://github.com/sehoung/GPMC_AIS_PSHA)

## Related Research

This work builds upon the adaptive importance sampling framework for seismic hazard analysis introduced in:

Houng, S. E., & Ceferino, L. (2025).
Fast Probabilistic Seismic Hazard Analysis Through Adaptive Importance Sampling.
*Bulletin of the Seismological Society of America*, 115(2), 646–663.

- **Paper:** https://doi.org/10.1785/0120240153
- **Code:** [AIS-PSHA](https://github.com/DisasterRiskAnalysisLab-UCBerkeley/ais_psha)

## Funding and Acknowledgments

This research was supported by:

- National Science Foundation (NSF), Division of Civil, Mechanical and Manufacturing Innovation (CMMI), Award No. 2541220.
- Department of Civil and Environmental Engineering, University of California, Berkeley.

The authors also acknowledge Kurt Walter Soncco Sinchi (UC Berkeley) for providing Python code used in the numerical examples.

## License and Intellectual Property

The source code is publicly available under the University of California software license included in this repository, which permits use, modification, and redistribution for educational, research, and nonprofit purposes, subject to its terms.

A patent application related to the methodology was disclosed in the original publication. However, the authors do not intend to pursue the application further.

The authors encourage the research community to use, evaluate, and build upon the methodology.

See the [LICENSE](LICENSE) file for the applicable software licensing terms.

## Maintenance Status

This repository contains research software associated with the 2026 publication. It is hosted by the Disaster Risk Analysis Lab to facilitate research dissemination, reproducibility, and further development.

## Citation

If you use this code or methodology in your research, please cite:

Houng, S. E., Ceferino, L., & Abrahamson, N. (2026).
Fast Propagation of Epistemic Uncertainty in Seismic Hazard via Adaptive Importance Sampling.
*Bulletin of the Seismological Society of America*, 116(4), 1709–1726.
https://doi.org/10.1785/0120250205

## Research Group

[Disaster Risk Analysis Lab](https://disasterrisklab.berkeley.edu/)  
Department of Civil and Environmental Engineering  
University of California, Berkeley
