# A score-based particle method for homogeneous Landau equation

This repository provides an efficient PyTorch implementation of the score-based particle method for solving the homogeneous Landau equation in collisional plasmas.

$$
\partial_t f(v)
= \nabla_v \cdot \int_{\mathbb{R}^d}
A(v-v_\ast)\,f(v)\,f(v_\ast)
\left(\nabla_v \log f(v) - \nabla_{v_\ast} \log f(v_\ast)\right)
\,\mathrm{d}v_\ast.
$$

## Requirements

Python 3.9+, PyTorch 2.0+, NumPy, SciPy, Matplotlib, and scikit-learn.

## Usage

Run these commands from the `code` directory.

| Experiment | Command |
| --- | --- |
| 2D BKW (default) | `python main.py --examples sec5.1` |
| 3D BKW | `python main.py --examples sec5.2` |
| 2D anisotropic Coulomb problem | `python main.py --examples sec5.3` |
| 3D Rosenbluth problem | `python main.py --examples sec5.4` |
| BKW reference entropy dissipation rates | `python diagnostics.py` |
| Convergence and density studies (Section 5.5) | `python experiments/convergence.py` |

Override the [presets](argument.py) with `--N` (particle count), `--dt` (time step), `--T` (final time), or `--network_type` (`mlp` or `resnet`). Use `--output` to change the default results directory, `result/<section>/`. Run `python main.py --help` for all options.

## Score matching losses

The solver first fits $s_\theta$ to the analytical initial score. At subsequent steps, `--loss_type` selects the loss on the current particle velocities $v_i$.

**ISM** (default) computes the divergence by automatic differentiation.

$$
\mathcal{L}_{\mathrm{ISM}}(\theta)
= \frac{1}{N}\sum_{i=1}^{N}
\left[\lVert s_\theta(v_i)\rVert_2^2 + 2\,\nabla_v\cdot s_\theta(v_i)\right].
$$

**DSM** estimates the divergence using centered differences along independent Gaussian directions $\xi_{im}\sim\mathcal{N}(0,I_d)$. Here $h$ is `--noise_level` and $M$ is `--noise_sample`.

$$
\mathcal{L}_{\mathrm{DSM}}(\theta)
= \frac{1}{N}\sum_{i=1}^{N}
\left[
\lVert s_\theta(v_i)\rVert_2^2 +
\frac{1}{Mh}\sum_{m=1}^{M}
\xi_{im}^{\mathsf{T}}
\bigl(s_\theta(v_i+h\xi_{im})-s_\theta(v_i-h\xi_{im})\bigr)
\right].
$$

## Reference

[1] Yan Huang and Li Wang. [A score-based particle method for homogeneous Landau equation](https://doi.org/10.1016/j.jcp.2025.114053). *Journal of Computational Physics*, 114053 (2025).

If you find this repository useful, please consider citing the paper.

```bibtex
@article{HUANG2025114053,
  title   = {A score-based particle method for homogeneous Landau equation},
  journal = {Journal of Computational Physics},
  pages   = {114053},
  year    = {2025},
  issn    = {0021-9991},
  doi     = {https://doi.org/10.1016/j.jcp.2025.114053},
  url     = {https://www.sciencedirect.com/science/article/pii/S0021999125003365},
  author  = {Yan Huang and Li Wang},
}
```
