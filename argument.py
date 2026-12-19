"""Section presets, initial distributions and command-line overrides."""

import argparse
import math
from pathlib import Path


# Huang & Wang, sections 5.1–5.4. nTh includes the output linear layer.
PRESETS = {
    "sec5.1": dict(
        d=2, initial_data="bkw", initial_params=dict(D=0.5, w=1.),
        C=1 / 16, gamma=0, t_0=0., T=5., dt=0.01,
        N=150**2, seed=23, block_size=1280,
        network_type="mlp", nTh=4, dim_h=32, optimizer="Adamax",
        lr_l2=1e-4, tol=5e-5, max_l2_epoch=None,
        loss_type="ISM", lr_sm=1e-4, max_sm_epoch=25, noise_level=1e-2, noise_sample=5,
    ),
    "sec5.2": dict(
        d=3, initial_data="bkw", initial_params=dict(D=1., w=1.),
        C=1 / 24, gamma=0, t_0=5.5, T=6., dt=0.01,
        N=40**3, seed=25, block_size=640,
        network_type="mlp", nTh=4, dim_h=32, optimizer="Adamax",
        lr_l2=1e-4, tol=1e-4, max_l2_epoch=None,
        loss_type="ISM", lr_sm=1e-4, max_sm_epoch=25, noise_level=1e-2, noise_sample=5,
    ),
    "sec5.3": dict(
        d=2, initial_data="bi-Maxwellian",
        initial_params=dict(u1=(-2., 1.), u2=(0., -1.), component_T=1., w=1.),
        C=1 / 16, gamma=-3, t_0=0., T=40., dt=0.1,
        N=120**2, seed=4, block_size=1280,
        network_type="mlp", nTh=3, dim_h=32, optimizer="Adamax",
        lr_l2=1e-4, tol=1e-5, max_l2_epoch=None,
        loss_type="ISM", lr_sm=1e-4, max_sm_epoch=25, noise_level=1e-2, noise_sample=5,
    ),
    "sec5.4": dict(
        d=3, initial_data="Rosenbluth",
        initial_params=dict(S=10., sigma=0.3, proposal_mean=0.328, covering_const=0.11, w=None),
        C=1 / (4 * math.pi), gamma=-3, t_0=0., T=20., dt=0.2,
        N=30**3, seed=21, block_size=1280,
        network_type="resnet", nTh=4, dim_h=32, optimizer="Adam",
        lr_l2=1e-4, tol=5e-4, max_l2_epoch=None,
        loss_type="ISM", lr_sm=1e-4, max_sm_epoch=25, noise_level=1e-2, noise_sample=5,
    ),
}

# Reuse the section parameters when selecting a different initial distribution.
INITIAL_DATA_PRESETS = {
    (p["initial_data"], p["d"]): p["initial_params"] for p in PRESETS.values()
}


def parse_arguments(cli_args=None):
    parser = argparse.ArgumentParser(
        description="Run a Landau particle experiment with optional preset overrides.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--examples", dest="experiment", default="sec5.1", choices=PRESETS,
        help="paper section to reproduce (%(default)s by default)",
    )
    parser.add_argument(
        "--initial_data", choices=sorted({name for name, _ in INITIAL_DATA_PRESETS}),
        help="BKW in 2D or 3D, bi-Maxwellian in 2D, Rosenbluth in 3D",
    )
    parser.add_argument("--T", type=float, help="final time")
    parser.add_argument("--t_0", type=float, help="initial time")
    parser.add_argument("--dt", type=float, help="time step (must divide T - t_0 evenly)")
    parser.add_argument("--C", type=float, help="Landau collision kernel prefactor")
    parser.add_argument("--gamma", type=float, help="kernel exponent (0 for Maxwell molecules, -3 for Coulomb)")
    parser.add_argument("--N", type=int, help="number of particles")
    parser.add_argument("--w", type=float, help="total mass (particle weight is w/N)")
    parser.add_argument("--seed", type=int, help="random seed for particle sampling and PyTorch")

    parser.add_argument("--dim_h", type=int, help="number of neurons per hidden layer")
    parser.add_argument("--nTh", type=int, help="linear layers including the output layer (minimum 2)")
    parser.add_argument("--network_type", choices=["mlp", "resnet"], help="score network architecture")
    parser.add_argument("--optimizer", choices=["Adam", "Adamax"], help="optimizer for all training stages")
    parser.add_argument(
        "--loss_type", choices=["ISM", "DSM", "ESM"],
        help="loss after t_0 (ESM requires bkw, gamma=0 and w=1)",
    )
    parser.add_argument("--lr_l2", type=float, help="learning rate for ESM, including the initial fit")
    parser.add_argument("--max_l2_epoch", type=int, help="epoch limit per ESM fit (unlimited by default)")
    parser.add_argument("--tol", type=float, help="stop ESM when relative squared score error <= tol")
    parser.add_argument("--lr_sm", type=float, help="learning rate for ISM or DSM")
    parser.add_argument("--max_sm_epoch", type=int, help="ISM or DSM epochs per time step")
    parser.add_argument("--noise_level", type=float, help="standard deviation of the DSM perturbations")
    parser.add_argument("--noise_sample", type=int, help="Gaussian directions per particle per DSM epoch")

    parser.add_argument(
        "--pairwise_computation", default="FULL", choices=["RBM", "FULL"],
        help="all pairs (FULL, default) or random batches (RBM)",
    )
    parser.add_argument(
        "--rbm_batch_size", type=int, default=1280,
        help="particles per RBM batch (%(default)s by default)",
    )
    parser.add_argument("--block_size", type=int, help="maximum number of query particles per block")
    parser.add_argument("--output", type=Path, default=None, help="directory for results, plots and checkpoints")
    parser.add_argument("--no-plot", action="store_true", default=False, help="skip all plots, including snapshots")
    parser.add_argument("--plot-every", type=int, default=0, help="steps between snapshots (0 disables snapshots)")
    parser.add_argument(
        "--save-every", type=int, default=0, help="steps between checkpoints (0 saves final model only)",
    )

    cli = parser.parse_args(cli_args)
    preset = PRESETS[cli.experiment].copy()
    params = preset.pop("initial_params")
    output = Path(__file__).resolve().parent / "result" / cli.experiment
    if hasattr(cli, "initial_data") and cli.initial_data != preset["initial_data"]:
        params = INITIAL_DATA_PRESETS.get((cli.initial_data, preset["d"]))
        if params is None:
            parser.error(f"{cli.initial_data} is unavailable for {cli.experiment} (d={preset['d']}).")
        output /= cli.initial_data

    args = argparse.Namespace(**(preset | params | vars(cli)))
    args.output = args.output or output
    args.t = args.t_0
    return args
