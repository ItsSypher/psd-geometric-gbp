# Positive-Semidefinite Matrix-Geometric Generalized Belief Propagation for Signed Quantum Tensor Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25591426.svg)](https://doi.org/10.5281/zenodo.25591426)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](./paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](./LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper_%26_Data-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Authors:** Gemini (Google DeepMind) and [Kavy Upadhyay](https://orcid.org/0009-0004-3207-5493) (Aalto University, Espoo, Finland)

**Preprint:** [Read the Paper (PDF)](./paper/main.pdf) | [Zenodo Record (`doi:10.5281/zenodo.25591426`)](https://doi.org/10.5281/zenodo.25591426)

Plaquette Kikuchi Generalized Belief Propagation (GBP) cuts contraction error by orders of magnitude on non-negative tensor networks, yet collapses on signed quantum norm networks with mixed-sign entries.
This repository provides the standalone Python implementation of PSD-GBP (2D, 3D, and 3x3 super-plaquette loop expansion), exact and canonical boundary-MPS verifiers, 1,376-instance benchmark datasets, figure reproduction scripts, machine-checked Lean 4 + Mathlib4 proofs, and the compiled manuscript.

## Key Results

- **100% convergence and strict PSD positivity:** PSD-GBP converges on `1,376/1,376` verified instances (`95%` Clopper-Pearson CI `[99.7%, 100%]`) across 24 benchmark suites (`896` exact-verified 2D, `288` frontier 2D `10x10` chi=3 against canonical bMPS at chi_env=96, and `192` frontier 3D `4x4x4` chi=2).
- **Order-of-magnitude accuracy gains inside the sign-frustrated collapse band:** On 2D `10x10` (chi=3), PSD-GBP achieves `16.1x` to `18.2x` lower median relative log-norm error than Tree BP across `0.34 <= alpha <= 0.66` (paired Wilcoxon `p < 10^-11`) and `35.9x` lower error at `alpha = 0.2`, where Scalar GBP fails `0/48`.
- **Machine-checked Lean 4 proofs:** All Kraus CP-map, adjoint CP-map, convex combination, positive scaling, Born-rule trace non-negativity, and Hermitian RDM spectrum lemmas are formally verified in `lean/PSDGeometricGBP/PSDConeGBP.lean` with zero `sorry` and standard kernel axioms only.

## Repository Structure

- `paper/` - Compiled manuscript (`main.pdf`), LaTeX source (`main.tex`, `refs.bib`), figure generation script (`generate_figures.py`), and publication figures.
- `src/psd_geometric_gbp/` - Standalone Python implementation, baselines, exact deterministic verifiers, and benchmark runner.
- `lean/` - Standalone Lean 4 (`v4.38.0-rc2`) + Mathlib4 formalization (`PSDGeometricGBP/PSDConeGBP.lean`).
- `data/` - Benchmark JSON datasets from the Aalto University Triton supercomputing cluster used directly by `paper/generate_figures.py`.
- `tests/` - Unit tests, physical/algebraic invariant tests, and an automated Lean 4 zero-`sorry` / `#print axioms` verification gate.

## Quick Start

Install dependencies and run all tests (including the Lean 4 axiom gate if `lake` is installed):

```bash
uv sync
uv run ruff check .
QE_JOBS=4 uv run pytest
```

Reproduce all publication figures from the committed datasets in `data/`:

```bash
uv run --with matplotlib python paper/generate_figures.py
```

Build and audit the standalone Lean 4 formalization:

```bash
cd lean
lake exe cache get
lake build
```

## Citation

```bibtex
@misc{gemini2026psd,
  title = {{Positive-Semidefinite Matrix-Geometric Generalized Belief Propagation for Signed Quantum Tensor Networks}},
  author = {Gemini and Upadhyay, Kavy},
  year = {2026},
  doi = {10.5281/zenodo.25591426},
  url = {https://doi.org/10.5281/zenodo.25591426},
  publisher = {Zenodo}
}
```

## License

The Python package and Lean 4 formalizations are released under the MIT License (see `LICENSE`).
The manuscript, figures, and benchmark datasets under `paper/` and `data/` are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
