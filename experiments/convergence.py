"""Standalone entropy and density experiments of Huang and Wang, section 5.5."""

from copy import copy
import math
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from argument import parse_arguments
import data
from main import save_settings, simulate, step_count
from model import Network


def settings():
    """Edit these settings to run a subset or change the convergence grids."""
    args = parse_arguments(["--examples", "sec5.1"])
    args.experiment = "conv_rate"
    args.output = args.output.parent / args.experiment
    args.study = "all"  # "N", "dt", "density" or "all"
    args.T = 1.0
    args.repeats = 20
    args.N_values = list(range(100, 10001, 100))
    args.dt_values = [0.005, 0.01, 0.02, 0.04]
    args.density_networks = ("mlp", "radial")
    return args


class RadialScore(torch.nn.Module):
    """Equation (25) evaluates a scalar MLP at |v| and multiplies by v."""

    def __init__(self, args):
        super().__init__()
        scalar = copy(args)
        scalar.d = 1
        self.h = Network(scalar)

    def forward(self, v):
        return self.h(v.norm(dim=-1, keepdim=True)) * v


def exact_entropy(t, args):
    """Integrate the 2D BKW entropy with u = |v|^2/(2K)."""
    K, P, Q = data.bkw_coefficients(t, args)

    def integrand(u):
        p = P + 2 * K * Q * u
        return math.exp(-u) * p * (math.log(p / (2 * math.pi * K)) - u)

    return quad(integrand, 0, np.inf, epsabs=1e-12, epsrel=1e-12)[0]


def maxwell_terms(v, s, jac):
    """Full Maxwell sums, without C or mass. Leading axes can index independent runs.

    With centered positions x and scores y, expand A(x_i-x_j)(y_i-y_j).
    The terms involving j reduce to second moments and the mean of A(x_j)y_j.
    This is the same finite particle sum as the direct kernel, in O(N) work.
    """
    x = v - v.mean(dim=-2, keepdim=True)
    y = s - s.mean(dim=-2, keepdim=True)
    n, d = v.shape[-2:]
    cov = x.mT @ x / n
    cross = x.mT @ y / n
    var = cov.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
    corr = cross.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
    xx = x.square().sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    local = xx * y - xy * x
    field = (
        local
        - local.mean(dim=-2, keepdim=True)
        + var[..., None] * y
        - y @ cov
        + x @ (2 * cross - cross.mT)
        - corr[..., None] * x
    )
    tr_jac = jac.diagonal(dim1=-2, dim2=-1).sum(-1)
    avg_zz = x[..., :, None] * x[..., None, :] + cov.unsqueeze(-3)
    div = (xx.squeeze(-1) + var) * tr_jac - (avg_zz * jac).sum((-1, -2)) - (d - 1) * (xy.squeeze(-1) + corr)
    return field, div


@torch.no_grad()
def final_entropy(initial, args, dt, device):
    """Independent trials share a leading batch dimension, never particles."""
    v0, f0 = initial
    v = torch.as_tensor(v0, dtype=torch.float64, device=device)
    log_f = torch.as_tensor(f0, dtype=v.dtype, device=device).log()
    alpha = args.C * dt
    for nt in range(step_count(args.t_0, args.T, dt)):
        t = args.t_0 + nt * dt
        s, jac = data.score_bkw(t, v, args, with_jac=True)
        field, div = maxwell_terms(v, s, jac)
        v = v - alpha * field
        log_f = log_f + alpha * div
    return log_f.mean(dim=-1).cpu().numpy()


def run_sweeps(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.study in ("N", "all"):
        exact = exact_entropy(args.T, args)
        trials = np.empty((len(args.N_values), args.repeats))
        seeds = np.arange(args.seed, args.seed + args.repeats)
        trial = copy(args)
        for i, n in enumerate(args.N_values):
            print(f"Entropy comparison for N={n}, {args.repeats} seeds")
            trial.N = n
            v0 = np.empty((len(seeds), n, args.d))
            f0 = np.empty((len(seeds), n))
            for j, seed in enumerate(seeds):
                trial.particle_seed = int(seed)
                v0[j], f0[j] = data.initial_data(trial)
            trials[i] = final_entropy((v0, f0), args, args.dt, device)
        errors = np.sqrt(np.mean((trials - exact) ** 2, axis=1))
        np.savez(
            args.output / "particle_convergence.npz",
            N=args.N_values,
            seeds=seeds,
            entropy=trials,
            exact=exact,
            error=errors,
        )
        if not args.no_plot:
            from plot import plot_convergence

            plot_convergence(args.output, "N", args.N_values, errors, -0.5)

    if args.study in ("dt", "all"):
        # The coarse and fine integrations must start at the very same particles.
        initial = data.initial_data(args)
        cache = {}
        pairs = []
        for dt in args.dt_values:
            print(f"Entropy comparison for dt={dt} and dt/2={dt/2}")
            for h in (dt, dt / 2):
                if h not in cache:
                    cache[h] = final_entropy(initial, args, h, device)
            pairs.append([cache[dt], cache[dt / 2]])
        coarse, fine = np.array(pairs).T
        errors = np.abs(coarse - fine)
        np.savez(
            args.output / "time_convergence.npz",
            dt=args.dt_values,
            entropy=coarse,
            entropy_half=fine,
            error=errors,
        )
        if not args.no_plot:
            from plot import plot_convergence

            plot_convergence(args.output, "dt", args.dt_values, errors, 1.0)
    print(f"Saved {args.output}")


def run(args):
    if args.study not in ("N", "dt", "density", "all"):
        raise ValueError(f"Unknown convergence study: {args.study}")
    if args.study in ("N", "all") and (args.repeats < 1 or min(args.N_values) < 1):
        raise ValueError("Particle counts and repeat count must be positive.")
    if args.study in ("dt", "all"):
        for dt in args.dt_values:
            step_count(args.t_0, args.T, dt)
    save_settings(args)
    if args.study in ("all", "N", "dt"):
        run_sweeps(args)
    if args.study in ("all", "density"):
        factories = {"mlp": Network, "radial": RadialScore}
        for name in args.density_networks:
            case = copy(args)
            case.parameterization = name
            case.output = args.output / name
            simulate(case, network_factory=factories[name])


if __name__ == "__main__":
    run(settings())
