"""Figures for a simulation or a saved result directory."""

import argparse
import gc
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

import data


def plot_particle_snapshot(
    result_dir,
    step,
    v,
    f,
    args,
    mask_1=None,
    mask_2=None,
    u_eq=None,
    radius_eq=None,
):
    plt.figure(figsize=(6, 5))
    if mask_1 is not None and mask_2 is not None:
        vmin = np.min(f)
        vmax = np.max(f)
        scatter = plt.scatter(
            v[mask_1, 0],
            v[mask_1, 1],
            c=f[mask_1],
            s=0.2,
            marker="o",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        plt.scatter(
            v[mask_2, 0],
            v[mask_2, 1],
            c=f[mask_2],
            s=0.2,
            marker="^",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        plt.colorbar(scatter, label="density f")
        legend_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="gray",
                markeredgecolor="gray",
                linestyle="none",
                label="Maxwellian 1",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="gray",
                markeredgecolor="gray",
                linestyle="none",
                label="Maxwellian 2",
            ),
        ]
    else:
        scatter = plt.scatter(v[:, 0], v[:, 1], c=f, s=0.2, cmap="viridis")
        plt.colorbar(scatter, label="density f")
        legend_handles = []

    if u_eq is not None and radius_eq is not None:
        circle = plt.Circle(
            (u_eq[0], u_eq[1]),
            radius_eq,
            color="r",
            fill=False,
            linewidth=1.5,
        )
        plt.gca().add_patch(circle)
        plt.scatter(u_eq[0], u_eq[1], s=30, c="red", marker="x")
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="x",
                color="red",
                linestyle="none",
                label="Equilibrium center",
            )
        )

    if legend_handles:
        plt.legend(handles=legend_handles, markerscale=2)

    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("$v_x$")
    plt.ylabel("$v_y$")
    plt.title(f"t = {args.t_0 + step * args.dt:.4g}")
    plt.tight_layout()
    plt.savefig(result_dir / f"scatter_{step}.png")
    plt.close()


def plot_snapshot(args, step, particles, density, labels):
    folder = args.output / "snapshots"
    folder.mkdir(exist_ok=True)
    options = {}
    if args.initial_data == "bi-Maxwellian" and labels is not None:
        # The corrected initial sample has the target mean and temperature.
        u = particles[0].mean(axis=0)
        T = np.mean((particles[0] - u)**2)
        options = dict(mask_1=labels == 0, mask_2=labels == 1, u_eq=u, radius_eq=np.sqrt(T))
    plot_particle_snapshot(folder, step, particles[step], density[step], args, **options)


def _save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def _indices(length, fractions):
    return np.unique(np.rint((length - 1) * np.array(fractions)).astype(int))


def _curve(folder, name, times, values, ylabel, reference=None):
    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    if reference is not None:
        ax.plot(times, reference, "--", lw=2, label="BKW quadrature")
    ax.plot(times, values, lw=1.8, label="Score-based particles")
    ax.set(xlabel="$t$", ylabel=ylabel)
    if reference is not None:
        ax.legend()
    _save(fig, folder, name)


def _bkw_curves(folder, result):
    t = result["time"]
    momentum = result["momentum"]
    _curve(folder, "momentum", t, np.linalg.norm(momentum - momentum[0], axis=1), r"$\|M(t)-M(0)\|_2$")
    _curve(folder, "energy", t, result["energy"], "Kinetic energy")
    _curve(folder, "fisher", t[:-1], result["fisher_divergence"], "Relative Fisher divergence")
    _curve(
        folder,
        "entropy_rate",
        t[:-1],
        result["entropy_decay_rate"],
        r"$\mathrm{d}H/\mathrm{d}t$",
        result["entropy_decay_rate_exact"],
    )
    if "l2_error" in result:
        _curve(folder, "L2", result["l2_time"], result["l2_error"], r"Relative $L^2$ error (KDE)")


def _slices(axis, d, offset):
    for component in range(2 if d == 2 else 1):
        line = np.full((len(axis), d), offset, dtype=float)
        line[:, component] = axis
        yield line


def _bkw_kde(folder, args, times, particles):
    n = 100 if args.d == 2 else 40
    axis = np.linspace(-4 + 4 / n, 4 - 4 / n, n)
    steps = _indices(len(times), [0.2, 0.5, 1] if args.d == 2 else [0, 0.5, 1])
    lines = list(_slices(axis, args.d, -4 / n if args.d == 2 else 0))
    fig, axs = plt.subplots(
        len(lines),
        len(steps),
        squeeze=False,
        figsize=(4.2 * len(steps), 3.4 * len(lines)),
        layout="constrained",
    )
    for row, line in enumerate(lines):
        for col, step in enumerate(steps):
            ax = axs[row, col]
            exact = data.density_bkw(times[step], line, args)
            estimate = data.kde(particles[step], line, 0.15)
            ax.plot(axis, exact, "--", lw=2, label="Analytical")
            ax.plot(axis, estimate, ".-", ms=4, label="KDE")
            ax.set(xlabel=("$v_x$", "$v_y$")[row], ylabel="$f$", title=f"$t={times[step]:g}$")
            ax.legend()
    _save(fig, folder, "kde")


def _bkw_particles(folder, args, result):
    times, V, S = result["time"], result["particles"], result["score"]
    steps = _indices(len(times), [0, 0.2, 1])
    fig, axs = plt.subplots(
        1, len(steps), figsize=(4 * len(steps), 4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, i in zip(axs, steps):
        ax.scatter(*V[i].T, s=1, alpha=0.6)
        ax.set(xlabel="$v_x$", ylabel="$v_y$", aspect="equal", title=f"$t={times[i]:g}$")
    _save(fig, folder, "particle_locations")

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    for j in range(min(args.N, 50)):
        ax.plot(*V[:, j].T, times, lw=1)
    ax.set(xlabel="$v_x$", ylabel="$v_y$", zlabel="$t$")
    _save(fig, folder, "trajectories")

    # S[k] was learned on V[k]. There is no score at the post-step endpoint.
    steps = np.unique(np.minimum(steps[1:], len(S) - 1))
    fig = plt.figure(figsize=(12, 7 * len(steps)), layout="constrained")
    for row, k in enumerate(steps):
        v = V[k]
        exact = data.score_bkw(times[k], torch.tensor(v), args).numpy()
        for c, label in enumerate(("$s_x$", "$s_y$")):
            for col in range(3):
                ax = fig.add_subplot(
                    2 * len(steps), 3, 3 * (2 * row + c) + col + 1, projection="3d" if col == 2 else None
                )
                for s, name in [(exact, "Analytical"), (S[k], "Learned")]:
                    if col == 2:
                        ax.scatter(*v.T, s[:, c], s=1, alpha=0.45, label=name)
                        ax.set(xlabel="$v_x$", ylabel="$v_y$", zlabel=label)
                    else:
                        ax.scatter(v[:, col], s[:, c], s=1, alpha=0.45, label=name)
                        ax.set(xlabel=("$v_x$", "$v_y$")[col], ylabel=label)
                ax.set_title(f"{label} at $t={times[k]:g}$")
                if col == 0:
                    ax.legend(markerscale=4)
    _save(fig, folder, "score")


def _particle_figures(folder, args, result):
    t, V, F = result["time"], result["particles"], result["density"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, label in zip(axs, ["energy", "entropy"], ["Kinetic energy", "Entropy"]):
        ax.plot(t, result[key], lw=2)
        ax.set(xlabel="$t$", ylabel=label)
    _save(fig, folder, "macro")

    if args.d == 2:
        steps = _indices(len(t), [0, 0.25, 0.5, 1])
        fig = plt.figure(figsize=(9, 4.4 * ((len(steps) + 1) // 2)))
        for k, i in enumerate(steps):
            ax = fig.add_subplot((len(steps) + 1) // 2, 2, k + 1, projection="3d")
            ax.scatter(*V[i].T, F[i], s=1, alpha=0.6)
            ax.set(xlabel="$v_x$", ylabel="$v_y$", zlabel="$f$", title=f"$t={t[i]:g}$")
        _save(fig, folder, "density")

    L, n, bandwidth = (10, 120, 0.3) if args.d == 2 else (1, 100, 0.04)
    axis = np.linspace(-L + L / n, L - L / n, n)
    lines = list(_slices(axis, args.d, -L / n if args.d == 2 else L / n))
    fig, axs = plt.subplots(
        1, len(lines), figsize=(5.5 * len(lines), 4), squeeze=False, layout="constrained"
    )
    for k, line in enumerate(lines):
        ax = axs[0, k]
        for step in _indices(len(t), [0, 0.5, 1]):
            if step == 0:
                values = data.initial_density(line, args)
            else:
                values = args.w * data.kde(V[step], line, bandwidth)
            ax.plot(axis, values, ".-", ms=4, label=f"$t={t[step]:g}$")
        ax.set(xlabel=("$v_x$", "$v_y$")[k], ylabel="$f$")
        ax.legend()
    _save(fig, folder, "kde")


def plot_convergence(folder, key, values, errors, slope):
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    x = np.asarray(values, dtype=float)
    ref = errors[0] * (x / x[0]) ** slope
    ax.loglog(x, errors, "o-", ms=4, label="Entropy error")
    ax.loglog(x, ref, "--", lw=2, label=f"Reference slope {slope:g}")
    ax.set(
        xlabel="$N$" if key == "N" else r"$\Delta t$", ylabel="$e_N$" if key == "N" else r"$e_{\Delta t}$"
    )
    ax.grid(which="both", alpha=0.25)
    ax.legend()
    _save(fig, folder / "fig", f"convergence_{key}")


def plot_results(args, result):
    folder = args.output / "fig"
    times, V = result["time"], result["particles"]
    if args.experiment == "conv_rate":
        fig = plt.figure(figsize=(6, 5.5))
        ax = fig.add_subplot(projection="3d")
        v, density = V[-1], result["density"][-1]
        exact = data.density_bkw(times[-1], v, args)
        ax.scatter(*v.T, exact, s=2, label="Analytical")
        label = getattr(args, "parameterization", args.network_type)
        ax.scatter(*v.T, density, s=2, alpha=0.6, label=label)
        ax.set(xlabel="$v_x$", ylabel="$v_y$", zlabel="$f$", title=f"$t={times[-1]:g}$")
        ax.legend(markerscale=4)
        _save(fig, folder, "density")
    elif args.initial_data == "bkw" and "fisher_divergence" in result:
        _bkw_curves(folder, result)
        _bkw_kde(folder, args, times, V)
        if args.d == 2:
            _bkw_particles(folder, args, result)
    else:
        _particle_figures(folder, args, result)
        if not args.plot_every:
            for step in (0, len(V) - 1):
                plot_snapshot(args, step, V, result["density"], result.get("labels"))


def replot(folder):
    """Redraw figures from the run's own configuration, without training."""
    with (folder / "config.json").open(encoding="utf-8") as file:
        args = argparse.Namespace(**json.load(file))
    args.output = folder
    if getattr(args, "entropy_only", False):
        _curve(
            folder / "fig",
            "entropy_rate_exact",
            np.load(folder / "time.npy"),
            np.load(folder / "entropy_decay_rate_exact.npy"),
            r"BKW $\mathrm{d}H/\mathrm{d}t$",
        )
    elif args.experiment == "conv_rate" and not (folder / "particles.npy").exists():
        for key, filename, slope in [("N", "particle_convergence", -0.5), ("dt", "time_convergence", 1.0)]:
            path = folder / f"{filename}.npz"
            if path.exists():
                with np.load(path) as values:
                    plot_convergence(folder, key, values[key], values["error"], slope)
        for subfolder in getattr(args, "density_networks", ("mlp", "radial")):
            if (folder / subfolder / "particles.npy").exists():
                replot(folder / subfolder)
    else:
        # A convergence figure only needs the final frame. Do not leave its
        # trajectory files mapped while Matplotlib holds references to the data.
        if args.experiment == "conv_rate" and not args.plot_every:
            result = {
                name: np.array(np.load(folder / f"{name}.npy", mmap_mode="r")[-1:])
                for name in ("time", "particles", "density")
            }
        else:
            result = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
        if not getattr(args, "l2_every", 1):
            result.pop("l2_error", None)
        if args.plot_every:
            for i in range(0, len(result["time"]), args.plot_every):
                plot_snapshot(args, i, result["particles"], result["density"], result.get("labels"))
        plot_results(args, result)
        # Closed Matplotlib figures can retain mapped arrays through reference cycles on Windows.
        del result
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redraw figures from a saved experiment")
    parser.add_argument("folder", type=Path)
    replot(parser.parse_args().folder)
