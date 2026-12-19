import json
import math

import numpy as np
import torch

from argument import parse_arguments
import data
from model import Network
from score import ScoreLandau


def save_settings(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, default=str)


def step_count(t_0, T, dt):
    if dt <= 0 or T <= t_0:
        raise ValueError("Require dt > 0 and T > t_0.")
    steps = (T - t_0) / dt
    count = round(steps)
    if count < 1 or not math.isclose(steps, count, abs_tol=1e-9):
        raise ValueError("(T - t_0) must be a positive integer multiple of dt.")
    return count


def time_grid(args):
    steps = step_count(args.t_0, args.T, args.dt)
    return args.t_0 + np.arange(steps + 1) * args.dt


def simulate(args, *, network_factory=Network):
    """Run one experiment, retaining the network and optimizer across time steps."""
    bkw_reference = args.initial_data == "bkw" and args.gamma == 0 and args.w == 1
    if args.loss_type == "ESM" and not bkw_reference:
        raise ValueError("Explicit scores after t_0 require bkw initial data, gamma=0 and w=1.")
    times = time_grid(args)
    torch.manual_seed(args.seed)
    v, f, labels = data.initial_data(args, return_labels=True)
    save_settings(args)
    solver = ScoreLandau(v, args, network_factory)

    V = np.empty((len(times), *v.shape))
    F = np.empty((len(times), len(v)))
    S = np.empty((len(times) - 1, *v.shape), dtype=np.float32)
    rates = np.empty(len(times) - 1)
    V[0], F[0] = v, f
    snapshots = not args.no_plot and args.plot_every > 0
    if snapshots:
        from plot import plot_snapshot

        plot_snapshot(args, 0, V, F, labels)

    for nt, t in enumerate(times[:-1]):
        args.t = float(t)
        print(f"{args.experiment}  {nt+1}/{len(rates)}  t={t:.6g}")
        solver.train("ESM" if nt == 0 else args.loss_type)
        if args.save_every and (nt + 1) % args.save_every == 0:
            solver.save_model(nt)
        v, f, rates[nt], S[nt] = solver.update(solver.v, f)
        if not (np.isfinite(v).all() and np.isfinite(f).all() and (f > 0).all()):
            raise FloatingPointError(f"Invalid particle or density at t={times[nt+1]:.6g}.")
        V[nt + 1], F[nt + 1] = v, f
        if snapshots and (nt + 1) % args.plot_every == 0:
            plot_snapshot(args, nt + 1, V, F, labels)

    solver.save_model(len(rates) - 1, final=True)
    results = {
        "time": times,
        "particles": V,
        "density": F,
        "score": S,
        "momentum": args.w * V.mean(axis=1),
        "energy": args.w * np.einsum("tnd,tnd->t", V, V) / args.N,
        "entropy": args.w * np.log(F).mean(axis=1),
        "entropy_decay_rate": rates,
    }
    if labels is not None:
        results["labels"] = labels
    if bkw_reference:
        from diagnostics import bkw_diagnostics

        results.update(bkw_diagnostics(args, times, V, S, solver.device))
    for name, values in results.items():
        np.save(args.output / f"{name}.npy", values)
    if not args.no_plot:
        from plot import plot_results

        plot_results(args, results)
    print(f"Saved {args.output}")
    return results


def main(cli_args=None):
    simulate(parse_arguments(cli_args))


if __name__ == "__main__":
    main()
