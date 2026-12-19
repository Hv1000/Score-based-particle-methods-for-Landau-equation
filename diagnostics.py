"""BKW comparisons on the same cell-centered grids as the notebooks."""

import numpy as np
import torch

import data

# (domain half-width, cells per axis) from the entropy notebooks.
# Use (3., 40) for the 3D grid inferred from the archived H_rate_ext.npy.
ENTROPY_GRIDS = {2: (4., 100), 3: (4., 50)}


def entropy_reference(times, args):
    """Quadrature of the signed entropy derivative on [-L, L]^d.

    For s(x)=a(x)x the pair integrand is
    (a(x)-a(y))^2 (|x|^2 |y|^2 - (x.y)^2).
    By grid symmetry, the angular factor averages to (1-1/d)|x|^2|y|^2
    on each pair of shells. Grouping equal radii avoids a quadratic loop.
    """
    d = args.d
    L, n = ENTROPY_GRIDS[d]
    h = 2 * L / n
    axis2 = np.arange(1 - n, n, 2) ** 2
    radii2 = axis2
    for _ in range(d - 1):
        radii2 = np.add.outer(radii2, axis2)
    shells, count = np.unique(radii2, return_counts=True)
    # A zero-radius shell has zero angular factor. Its BKW score can be singular.
    count = count[shells > 0]
    r2 = shells[shells > 0] * (h / 2) ** 2
    rates = np.empty(len(times))
    for i, t in enumerate(times):
        K, P, Q = data.bkw_coefficients(t, args)
        f = np.exp(-r2 / (2 * K)) * (P + Q * r2) / (2 * np.pi * K) ** (d / 2)
        a = -1 / K + 2 * Q / (P + Q * r2)
        weights = count * h**d * f * r2
        rates[i] = -args.C * (1 - 1 / d) * (weights.sum() * (weights @ (a * a)) - (weights @ a) ** 2)
    return rates


def kde_grid(v, axis, bandwidth, device):
    """Evaluate the product Gaussian KDE on a square or cubic grid."""
    x = torch.as_tensor(axis, device=device, dtype=torch.float32)
    particles = torch.as_tensor(v, device=device, dtype=x.dtype)
    n, d = particles.shape
    result = x.new_zeros(len(x), len(x) ** (d - 1))
    for block in particles.split(4096):
        kernels = torch.exp(-0.5 * ((x - block[:, :, None]) / bandwidth).square())
        rest = kernels[:, 1]
        if d == 3:
            rest = (rest[:, :, None] * kernels[:, 2, None, :]).flatten(1)
        result.addmm_(kernels[:, 0].T, rest)
    scale = n * (np.sqrt(2 * np.pi) * bandwidth) ** d
    return result.cpu().numpy().reshape((len(x),) * d) / scale


def bkw_diagnostics(args, times, particles, scores, device):
    fisher = np.empty(len(scores))
    for i, s in enumerate(scores):
        v = torch.from_numpy(particles[i])
        exact = data.score_bkw(times[i], v, args).numpy()
        fisher[i] = np.sum((s - exact) ** 2) / np.sum(exact**2)
    results = {
        "fisher_divergence": fisher,
        "entropy_decay_rate_exact": entropy_reference(times[:-1], args),
    }
    size = 100 if args.d == 2 else 40
    axis = np.linspace(-4 + 4 / size, 4 - 4 / size, size)
    grid = np.stack(np.meshgrid(*([axis] * args.d), indexing="ij"), axis=-1).reshape(-1, args.d)
    errors = np.empty(len(times))
    for i, t in enumerate(times):
        exact = data.density_bkw(t, grid, args)
        estimate = kde_grid(particles[i], axis, 0.15, device).ravel()
        errors[i] = np.linalg.norm(estimate - exact) / np.linalg.norm(exact)
    results.update(l2_time=times, l2_error=errors)
    return results


def save_references():
    """Compute the two reference curves without running the neural solver."""
    from argument import parse_arguments
    from main import save_settings, time_grid

    for name in ("sec5.1", "sec5.2"):
        args = parse_arguments(["--examples", name])
        args.output /= "reference"
        args.entropy_only = True
        args.entropy_L, args.entropy_n = ENTROPY_GRIDS[args.d]
        times = time_grid(args)[:-1]
        save_settings(args)
        np.save(args.output / "time.npy", times)
        np.save(args.output / "entropy_decay_rate_exact.npy", entropy_reference(times, args))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    save_references()
