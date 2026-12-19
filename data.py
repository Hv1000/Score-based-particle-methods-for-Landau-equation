"""Homogeneous initial data with one global moment correction per sample."""

import math

import numpy as np


def bkw_coefficients(t, args):
    d = args.d
    K = 1 - args.D * math.exp(-2 * args.C * (d - 1) * t)
    if not d / (d + 2) <= K <= 1:
        raise ValueError(f"BKW requires d/(d+2) <= K <= 1. Check the initial time (K={K:.6g}).")
    P = ((d + 2) * K - d) / (2 * K)
    Q = (1 - K) / (2 * K**2)
    return K, P, Q


def rosenbluth_moments(S, sigma):
    """Return the mass and temperature from the radial moments of exp(-S (x-1)^2)."""
    q = 1 / (2 * S)
    i0 = 0.5 * math.sqrt(math.pi / S) * math.erfc(-math.sqrt(S))
    moments = [i0, i0 + q * math.exp(-S)]
    for k in range(2, 5):
        moments.append(moments[-1] + (k - 1) * q * moments[-2])
    mass = 4 * math.pi * sigma**3 * moments[2] / S**2
    temperature = sigma**2 * moments[4] / (3 * moments[2])
    return mass, temperature


def moment_correction(v, u, T):
    """Match the mean u and mean squared speed |u|^2 + d*T of the whole sample."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 2 or not v.size:
        raise ValueError("Expected a nonempty (N, d) velocity array.")
    if not np.isfinite(T) or T < 0:
        raise ValueError("Target temperature must be finite and nonnegative.")
    if T == 0:
        return np.full_like(v, u)
    centered = v - v.mean(axis=0)
    sample_T = np.mean(centered**2)
    if sample_T == 0:
        raise ValueError("Matching positive temperature requires distinct velocities.")
    centered *= np.sqrt(T / sample_T)
    return centered + u


def initial_data(args, *, return_labels=False):
    """Return corrected velocities and density. Resolve automatic Rosenbluth mass in args.w."""
    seed = getattr(args, "particle_seed", None)
    if seed is None:
        seed = args.seed
    rng = np.random.RandomState(seed)
    labels = None

    if args.initial_data == "bkw":
        K, P, _ = bkw_coefficients(args.t_0, args)
        v = sample_bkw(args.N, args.d, K, P, rng)
        u, T = 0., 1.

    elif args.initial_data == "bi-Maxwellian":
        v, labels = sample_bi_maxwellian(args, rng)
        u1, u2 = np.asarray(args.u1), np.asarray(args.u2)
        u = (u1 + u2) / 2
        T = args.component_T + np.mean((u1 - u2)**2) / 4

    elif args.initial_data == "Rosenbluth":
        v = sample_rosenbluth(args, rng)
        mass, T = rosenbluth_moments(args.S, args.sigma)
        if args.w is None:
            args.w = mass
        u = 0.

    else:
        raise ValueError(f"Unsupported initial data: {args.initial_data}")

    v = moment_correction(v, u, T)
    f = initial_density(v, args)
    return (v, f, labels) if return_labels else (v, f)


def sample_bkw(n, d, K, P, rng):
    """Sample squared speeds from two gamma laws and directions uniformly on the sphere."""
    first = rng.rand(n) < P
    r2 = np.empty(n)
    m = first.sum()
    r2[first] = rng.gamma(d / 2, 2 * K, size=m)
    r2[~first] = rng.gamma(d / 2 + 1, 2 * K, size=n - m)
    z = rng.randn(n, d)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.sqrt(r2)[:, None] * z


def sample_bi_maxwellian(args, rng):
    """Draw a balanced sample and keep the component labels for the particle plots."""
    v = np.sqrt(args.component_T) * rng.randn(args.N, args.d)
    half = args.N // 2
    order = np.argpartition(rng.rand(args.N), half)
    v[order[:half]] += args.u1
    v[order[half:]] += args.u2
    labels = np.ones(args.N, dtype=int)
    labels[order[:half]] = 0
    return v, labels


def sample_rosenbluth(args, rng):
    var = args.sigma**2 / (2 * args.S)
    batch_size = max(1000, 10 * args.N)
    samples_r = []
    while len(samples_r) < args.N:
        r = rng.normal(args.proposal_mean, np.sqrt(var), size=batch_size)
        target = np.where(r > 0, r**2 * np.exp(-(r - args.sigma)**2 / (2 * var)), 0.)
        proposal = np.exp(-(r - args.proposal_mean)**2 / (2 * var))
        accepted = rng.rand(batch_size) < target / (args.covering_const * proposal)
        samples_r.extend(r[accepted].tolist())

    r = np.array(samples_r[:args.N])[:, None]
    phi = 2 * np.pi * rng.rand(args.N, 1)
    theta = np.arccos(1 - 2 * rng.rand(args.N, 1))
    v_x = r * np.sin(theta) * np.cos(phi)
    v_y = r * np.sin(theta) * np.sin(phi)
    v_z = r * np.cos(theta)
    return np.hstack((v_x, v_y, v_z))


def initial_density(v, args):
    """Evaluate the analytic initial density on particles or at arbitrary query points."""
    if args.initial_data == "bkw":
        return density_bkw(args.t_0, v, args)
    if args.initial_data == "bi-Maxwellian":
        T = args.component_T
        f1 = np.exp(-np.sum((v - args.u1)**2, axis=-1) / (2 * T))
        f2 = np.exp(-np.sum((v - args.u2)**2, axis=-1) / (2 * T))
        return 0.5 * (f1 + f2) / (2 * np.pi * T)
    if args.initial_data == "Rosenbluth":
        r = np.linalg.norm(v, axis=-1)
        return 1 / args.S**2 * np.exp(-args.S * (r - args.sigma)**2 / args.sigma**2)
    raise ValueError(f"Unsupported initial data: {args.initial_data}")


def initial_score(v, args, t=None):
    if args.initial_data == "bkw":
        return score_bkw(args.t_0 if t is None else t, v, args)
    if args.initial_data == "bi-Maxwellian":
        u1, u2 = v.new_tensor(args.u1), v.new_tensor(args.u2)
        T = args.component_T
        log_ratio = ((v - u2).square() - (v - u1).square()).sum(dim=-1, keepdim=True) / (2 * T)
        r1 = log_ratio.sigmoid()
        return (r1 * u1 + (1 - r1) * u2 - v) / T
    if args.initial_data == "Rosenbluth":
        r = v.norm(dim=-1, keepdim=True)
        return 2 * args.S / args.sigma**2 * (args.sigma / r - 1) * v
    raise ValueError(f"Unsupported initial data: {args.initial_data}")


def density_bkw(t, v, args):
    K, P, Q = bkw_coefficients(t, args)
    r2 = np.sum(v**2, axis=-1)
    return np.exp(-r2 / (2 * K)) * (P + Q * r2) / (2 * np.pi * K)**(args.d / 2)


def score_bkw(t, v, args, with_jac=False):
    K, P, Q = bkw_coefficients(t, args)
    b = 2 * Q / (P + Q * v.square().sum(dim=-1, keepdim=True))
    a = b - 1 / K
    if not with_jac:
        return a * v
    import torch

    eye = torch.eye(args.d, dtype=v.dtype, device=v.device)
    jac = a[..., None] * eye - b.square()[..., None] * v[..., :, None] * v[..., None, :]
    return a * v, jac


def kde(v, v_grid, bandwidth):
    from sklearn.neighbors import KernelDensity

    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(v)
    return np.exp(kde.score_samples(v_grid))
