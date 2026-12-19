# A score-based particle method for homogeneous Landau equation

This repository provides an efficient PyTorch implementation of the score-based particle method for solving the homogeneous Landau equation in collisional plasmas.

$$
\partial_t f(v)
= \nabla_v \cdot \int_{\mathbb{R}^d}
A(v-v_\ast)\,f(v)\,f(v_\ast)
\left(\nabla_v \log f(v) - \nabla_{v_\ast} \log f(v_\ast)\right)
\,\mathrm{d}v_\ast.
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

## Requirements

- Python 3.9 or later
- PyTorch 2.0 or later
- NumPy
- SciPy
- Matplotlib
- scikit-learn

## Usage

Run all commands from the `code` directory. Use `--examples` to select an experiment in [main.py](main.py). The default is `sec5.1`.

| Command | Particles | Time interval | Step size | Initial distribution |
| --- | ---: | --- | ---: | --- |
| `python main.py --examples sec5.1` | 22,500 | 0 to 5 | 0.01 | 2D BKW, sampled from a mixture of two gamma distributions for the squared speed |
| `python main.py --examples sec5.2` | 64,000 | 5.5 to 6 | 0.01 | 3D BKW, sampled from a mixture of two gamma distributions for the squared speed |
| `python main.py --examples sec5.3` | 14,400 | 0 to 40 | 0.1 | 2D mixture of two equally weighted Maxwellians centered at (−2, 1) and (0, −1), each with temperature 1 |
| `python main.py --examples sec5.4` | 27,000 | 0 to 20 | 0.2 | 3D Rosenbluth distribution with total mass determined by integrating the initial density |

| Standalone command | Calculation |
| --- | --- |
| `python diagnostics.py` | Compute the 2D and 3D BKW reference entropy dissipation rates. |
| `python experiments/convergence.py` | Run the convergence studies and density comparison from Section 5.5. |

### Parameters

Append options to a `main.py` command to override the preset in [argument.py](argument.py).

| Option | Description |
| --- | --- |
| `--N`, `--seed` | Set the particle count and random seed. |
| `--t_0`, `--T`, `--dt` | Set the initial time, final time, and step size. The time interval must contain an integer number of steps. |
| `--initial_data` | Choose `bkw` or `bi-Maxwellian` in 2D, or `bkw` or `Rosenbluth` in 3D. Changing the distribution preserves the dimension, collision kernel, and training settings. |
| `--C`, `--gamma`, `--w` | Set the collision strength, relative-speed exponent, and total mass. The Rosenbluth preset computes the mass automatically unless you supply `--w`. |
| `--network_type`, `--dim_h`, `--nTh` | Choose `mlp` or `resnet`, the hidden width, and the number of linear layers including the output layer. |
| `--optimizer` | Choose `Adam` or `Adamax` for both training stages. |
| `--lr_l2`, `--tol`, `--max_l2_epoch` | Set the initial learning rate, relative squared error tolerance, and optional epoch limit. By default, the initial fit has no epoch limit. |
| `--loss_type` | Select the loss after the initial fit. Options are `ISM` (default), `DSM`, and `ESM` (analytical BKW reference only). |
| `--lr_sm`, `--max_sm_epoch` | Set the learning rate and updates per time step for ISM or DSM. Defaults are `1e-4` and 25. |
| `--noise_level`, `--noise_sample` | For DSM, set the perturbation scale (default `1e-2`) and Gaussian directions per particle per epoch (default 5). |
| `--pairwise_computation` | Use `FULL` (default) for all particle pairs or `RBM` for random batches. |
| `--block_size`, `--rbm_batch_size` | Limit the number of query particles per block and set the random batch size, respectively. |
| `--device` | Choose `auto` (default), `cpu`, or `cuda`. |
| `--output` | Set the output directory for the run. |
| `--save-every`, `--plot-every`, `--no-plot` | Set the checkpoint and snapshot intervals in time steps, or disable plotting. |

To use the Maxwellian mixture with the Section 5.1 settings, append `--initial_data bi-Maxwellian` to the `sec5.1` command.

BKW sampling requires $d/(d+2) \le K(t_0) \le 1$. For `sec5.4`, use `--initial_data bkw --t_0 3` to select a compatible initial time. Analytical BKW errors and explicit score matching (`ESM`) after the initial step require `bkw` initial data, `gamma=0`, and `w=1`.

## Training settings

The presets follow [Algorithm 1 and equations (13)–(14)](https://arxiv.org/html/2405.05187v2#S2.SS3) and [Sections 5.1–5.4](https://arxiv.org/html/2405.05187v2#S5) of Huang and Wang's *A Score-Based Particle Method for Homogeneous Landau Equation*. Each hidden layer has 32 neurons and uses Swish (SiLU). The learning rates for the initial fit (`--lr_l2`) and subsequent score matching (`--lr_sm`) both default to `1e-4`.

| Experiment | Network | Hidden layers | Optimizer | Initial relative squared error tolerance |
| --- | --- | ---: | --- | ---: |
| sec5.1 | MLP | 3 | Adamax | 5e-5 |
| sec5.2 | MLP | 3 | Adamax | 1e-4 |
| sec5.3 | MLP | 2 | Adamax | 1e-5 |
| sec5.4 | ResNet | 3 | Adam | 5e-4 |

`nTh` counts all linear layers, including the output layer. Both networks follow the example PyTorch implementation. Every linear layer uses `trunc_normal_(mean=0, std=sqrt(1/fan_in))` for its weights and zero biases. The paper leaves the truncation interval unspecified, so the code uses the same PyTorch default bounds as the examples. In the 3D Coulomb experiment, the first hidden layer maps the input to the hidden representation, and each of the next two layers applies one residual update.

The initial fit uses all particles and stops when the relative squared error reaches `--tol`, which defaults to the value in the table. Subsequent ISM and DSM updates also use the full particle set.

Each run creates one optimizer. Switching from the initial fit to ISM or DSM changes the learning rate from `lr_l2` to `lr_sm` while retaining the optimizer's moment estimates and update count. The random seeds and block size limits come from the local examples.

## Score matching losses

At the initial time, [score.py](score.py) fits the network to the analytical score by explicit score matching. At each subsequent step, $v_1,\ldots,v_N\in\mathbb{R}^d$ denote the current particle velocities and $s_\theta(v)$ approximates $\nabla_v\log f(t,v)$.

### Implicit score matching (ISM)

With `--loss_type ISM`, the solver evaluates the divergence by automatic differentiation, taking the trace of the score Jacobian with respect to velocity.

$$
\mathcal{L}_{\mathrm{ISM}}(\theta)
= \frac{1}{N}\sum_{i=1}^{N}
\left[\lVert s_\theta(v_i)\rVert_2^2 + 2\,\nabla_v\cdot s_\theta(v_i)\right].
$$

### DSM with Gaussian perturbations

With `--loss_type DSM`, the solver estimates the divergence using centered differences. Let $h$ denote `--noise_level` and $M$ denote `--noise_sample`. At each epoch, the solver draws $M$ independent Gaussian vectors $\xi_{im}\sim\mathcal{N}(0,I_d)$ for each particle $i$ and minimizes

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

The squared norm uses the unperturbed velocity $v_i$. Each direction contributes a pair of opposite perturbations. The factor of 2 in the ISM loss cancels the 2 in the centered difference denominator $2h$.

## Solver and output files

All experiments run independently of the models and data in `../example/`. In [argument.py](argument.py), `PRESETS` defines each experiment's dimension, collision kernel, time grid, training settings, and default initial distribution. The `initial_params` entries specify `D` for BKW, the centers and temperature for the Maxwellian mixture, and `S` and `sigma` for Rosenbluth. When you switch distributions, `INITIAL_DATA_PRESETS` looks up the parameters by distribution and dimension.

The `initial_data(args)` function in [data.py](data.py) returns the initial velocities and their densities. It shifts and rescales the entire sample once to match the analytical mean velocity and mean squared speed, then evaluates the initial density at the corrected velocities. Both Maxwellian groups share one correction. Each independent sample in a convergence study receives its own correction. For Rosenbluth data, the function computes the mass and temperature from radial moments.

[model.py](model.py) implements `mlp` and `resnet`. [score.py](score.py) trains the network and advances the particles. Both the velocity and log-density updates use explicit Euler with the particles at the start of the step. The total mass is `w`, so each particle has weight `w/N`.

All four experiments use the same pairwise collision formula. The exponent `gamma` controls the power of the relative speed. In the default `FULL` mode, the solver processes query particles in blocks of at most `--block_size` particles. Each query interacts with all particles, so the work scales as $O(N^2)$. To restrict interactions to random batches, use `--pairwise_computation RBM --rbm_batch_size 1280`.

Results go to `result/<section>/` by default. If you change the initial distribution, the solver uses a subdirectory named after that distribution. **Reusing an output directory overwrites files with matching names.** Use `--output` to keep runs separate. Each run starts with a new network.

| Output | Contents |
| --- | --- |
| `config.json` | Settings used for the run, including the resolved total mass |
| `model/latest_s_net.pth` | Final network weights. Use `--save-every 10` to save additional checkpoints every ten steps. |
| `time.npy`, `particles.npy`, `density.npy`, `momentum.npy`, `energy.npy`, `entropy.npy` | Values at all time points, including both endpoints. Energy follows the examples' second-moment convention. |
| `score.npy`, `entropy_decay_rate.npy`, `fisher_divergence.npy` | Values at the start of each step, aligned with `time[:-1]`. The entropy rate is the signed derivative $dH/dt$. Fisher divergence is available for BKW runs with an analytical reference. |
| `l2_error.npy`, `l2_time.npy` | Relative $L^2$ errors of the BKW kernel density estimate (KDE) and the corresponding times |
| `fig/` | Plots. Use `--plot-every` to set the interval for additional particle snapshots or `--no-plot` to skip plotting. Blob comparisons and timing plots are currently omitted. |

## BKW reference entropy dissipation rates

The default runs for Sections 5.1 and 5.2 compute the reference rates using the analytical BKW solution. The standalone command in [Usage](#usage) computes both sets of rates without training a network.

`ENTROPY_GRIDS` in [diagnostics.py](diagnostics.py) defines the midpoint quadrature grids. Following the two notebooks, each axis spans $[-4,4]$ with 100 cells in 2D and 50 cells in 3D. The standalone script saves the results in each experiment's `reference/` directory.

The archived 3D results appear to use 40 cells per axis on $[-3,3]$. With that grid, the maximum absolute difference from the 50 values in `H_rate_ext.npy` is below `1e-7`.

## Convergence studies and density comparison

The `../example/conv_rate` directory contains only figures. The experiments here reconstruct [Section 5.5 of Huang and Wang](https://arxiv.org/html/2405.05187v2#S5.SS5) using the 2D BKW solution and a default final time of 1. The random seeds and the particle count for the time-step study were undocumented, so the code uses the `sec5.1` defaults. The figures alone do not uniquely determine the original numerical values.

Edit `settings()` in [experiments/convergence.py](experiments/convergence.py) to change the grids, repeat count, and `study`. The default `all` runs all three studies in sequence and saves the results under `result/conv_rate/`. Only the `N` and `dt` studies use the Maxwell kernel's moment expansion.

- `N` uses the analytical score and Jacobian to compare the final numerical entropy with the analytical entropy. The particle count ranges from 100 to 10,000 in increments of 100. The script computes the root mean square error over 20 seeds per particle count and saves `particle_convergence.npz`.
- `dt` uses the same initial particles for step sizes $dt$ and $dt/2$. It saves the absolute difference between the two final entropies in `time_convergence.npz`.
- `density` compares a standard MLP with the radial form $s(v)=h(|v|)v$. The radial model reuses a scalar MLP and the 2D BKW training settings. Results go to `mlp/` and `radial/`.
