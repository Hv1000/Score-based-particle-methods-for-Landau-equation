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

## Usage

Run the four main experiments with [main.py](main.py). Separate scripts compute the BKW reference values and run the convergence studies. All experiments run independently of the models and data in `../example/`.

### Quick start

The solver requires PyTorch 2, NumPy, SciPy, Matplotlib, and scikit-learn. Run all commands from the `code` directory.

The following command runs the 2D BKW experiment from Section 5.1.

```shell
python main.py
```

For a quick check of training, particle updates, and file output, run these commands.

```shell
python main.py --examples sec5.1 --N 128 --T 0.02 --max_l2_epoch 5 --max_sm_epoch 2 --output result/smoke
python plot.py result/smoke
python -m unittest discover -v
```

The first command caps the initial fit at five epochs, so a warning about missing the tolerance is expected. Full runs train until the loss reaches `--tol` by default. The second command regenerates plots from the saved results without retraining. The third runs the CPU regression tests.

## Choose an experiment

The default experiment is `sec5.1`.

| Command | Particles | Time interval | Step size | Initial distribution |
| --- | ---: | --- | ---: | --- |
| `python main.py --examples sec5.1` | 22,500 | 0 to 5 | 0.01 | 2D BKW, sampled from a mixture of two gamma distributions for the squared speed |
| `python main.py --examples sec5.2` | 64,000 | 5.5 to 6 | 0.01 | 3D BKW, sampled from a mixture of two gamma distributions for the squared speed |
| `python main.py --examples sec5.3` | 14,400 | 0 to 40 | 0.1 | 2D mixture of two equally weighted Maxwellians centered at (−2, 1) and (0, −1), each with temperature 1 |
| `python main.py --examples sec5.4` | 27,000 | 0 to 20 | 0.2 | 3D Rosenbluth distribution with total mass determined by integrating the initial density |

In [argument.py](argument.py), `PRESETS` defines the dimension, collision kernel, time grid, training settings, and default initial distribution for each section. The `initial_params` entries specify `D` for BKW, the centers and temperature for the Maxwellian mixture, and `S` and `sigma` for Rosenbluth. When you switch distributions, `INITIAL_DATA_PRESETS` looks up these parameters by distribution and dimension.

### Change the initial distribution

Use `--initial_data` to change the initial distribution while keeping the section's dimension, collision kernel, and training settings. The available choices are `bkw` and `bi-Maxwellian` in 2D, and `bkw` and `Rosenbluth` in 3D. To use the Maxwellian mixture with the Section 5.1 settings, run

```shell
python main.py --examples sec5.1 --initial_data bi-Maxwellian
```

BKW sampling requires $d/(d+2) \le K(t_0) \le 1$. If you select `bkw` for `sec5.4`, choose a compatible initial time such as `--t_0 3`. The solver computes errors against the analytical BKW solution and permits explicit score matching (`ESM`) after the initial step only when the initial distribution is `bkw`, `gamma=0`, and `w=1`.

For Rosenbluth data, `initial_data(args)` computes the mass and temperature from radial moments. The preset uses `w=None` to determine the total mass automatically. Use `--w` to override it. The run's `config.json` records the mass used.

The `initial_data(args)` function in [data.py](data.py) returns the initial velocities and their densities. It shifts and rescales the entire sample once to match the analytical mean velocity and mean squared speed, then evaluates the initial density at the corrected velocities. Both Maxwellian groups share one correction. Each independent sample in a convergence study receives its own correction.

## Training settings

The presets follow [Algorithm 1 and equations (13)–(14)](https://arxiv.org/html/2405.05187v2#S2.SS3) and [Sections 5.1–5.4](https://arxiv.org/html/2405.05187v2#S5) of Huang and Wang's *A Score-Based Particle Method for Homogeneous Landau Equation*. Each hidden layer has 32 neurons and uses Swish (SiLU). The learning rates for the initial fit (`--lr_l2`) and subsequent score matching (`--lr_sm`) both default to `1e-4`.

| Experiment | Network | Hidden layers | Optimizer | Initial relative squared error tolerance |
| --- | --- | ---: | --- | ---: |
| sec5.1 | MLP | 3 | Adamax | 5e-5 |
| sec5.2 | MLP | 3 | Adamax | 1e-4 |
| sec5.3 | MLP | 2 | Adamax | 1e-5 |
| sec5.4 | ResNet | 3 | Adam | 5e-4 |

`nTh` counts all linear layers, including the output layer. Both networks follow the example PyTorch implementation. Every linear layer uses `trunc_normal_(mean=0, std=sqrt(1/fan_in))` for its weights and zero biases. The paper leaves the truncation interval unspecified, so the code uses the same PyTorch default bounds as the examples. In the 3D Coulomb experiment, the first hidden layer maps the input to the hidden representation, and each of the next two layers applies one residual update.

The initial fit uses all particles and stops at the tolerance in the table. Set `--max_l2_epoch` to cap the number of epochs. The default is unlimited. Each subsequent time step uses `--max_sm_epoch` full-batch updates, with 25 updates by default. The default loss is implicit score matching (`ISM`), which computes the divergence by automatic differentiation.

Each run creates one optimizer. Switching from the initial fit to ISM or DSM changes the learning rate from `lr_l2` to `lr_sm` while retaining the optimizer's moment estimates and update count. The random seeds and block size limits come from the local examples.

With `--loss_type DSM`, `--noise_level` controls the perturbation scale (default `1e-2`). The solver draws `--noise_sample` directions per particle per epoch (default 5) and uses opposite perturbations along each direction to compute a centered difference.

## Solver and output files

[data.py](data.py) handles sampling, densities, and analytical scores. [model.py](model.py) implements `mlp` and `resnet`. [score.py](score.py) trains the network and advances the particles. Both the velocity and log-density updates use explicit Euler with the particles at the start of the step. The total mass is `w`, so each particle has weight `w/N`.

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

The default runs for Sections 5.1 and 5.2 compute the reference rates using the analytical BKW solution. To run both reference calculations separately, use

```shell
python diagnostics.py
```

`ENTROPY_GRIDS` in [diagnostics.py](diagnostics.py) defines the midpoint quadrature grids. Following the two notebooks, each axis spans $[-4,4]$ with 100 cells in 2D and 50 cells in 3D. The standalone script saves the results in each experiment's `reference/` directory.

The archived 3D results appear to use 40 cells per axis on $[-3,3]$. With that grid, the maximum absolute difference from the 50 values in `H_rate_ext.npy` is below `1e-7`.

## Convergence studies and density comparison

The `../example/conv_rate` directory contains only figures. The experiments here reconstruct [Section 5.5 of Huang and Wang](https://arxiv.org/html/2405.05187v2#S5.SS5) using the 2D BKW solution and a default final time of 1. The random seeds and the particle count for the time-step study were undocumented, so the code uses the `sec5.1` defaults. The figures alone do not uniquely determine the original numerical values.

```shell
python experiments/convergence.py
```

Edit `settings()` in [experiments/convergence.py](experiments/convergence.py) to change the grids, repeat count, and `study`. The default `all` runs all three studies in sequence and saves the results under `result/conv_rate/`. Only the `N` and `dt` studies use the Maxwell kernel's moment expansion.

- `N` uses the analytical score and Jacobian to compare the final numerical entropy with the analytical entropy. The particle count ranges from 100 to 10,000 in increments of 100. The script computes the root mean square error over 20 seeds per particle count and saves `particle_convergence.npz`.
- `dt` uses the same initial particles for step sizes $dt$ and $dt/2$. It saves the absolute difference between the two final entropies in `time_convergence.npz`.
- `density` compares a standard MLP with the radial form $s(v)=h(|v|)v$. The radial model reuses a scalar MLP and the 2D BKW training settings. Results go to `mlp/` and `radial/`.
