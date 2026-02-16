import argparse

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--examples', type=str, choices=['bkw_2d', 'bkw_3d', 'coulomb_2d', 'coulomb_3d'], help='Choice of examples')

    parser.add_argument('--T', type=float, help='time horizon')
    parser.add_argument('--t_0', type=float, default=0.0, help='starting time')
    parser.add_argument('--t', type=float, default=0.0, help='current time')
    parser.add_argument('--dt', type=float, help='time step size')    
    parser.add_argument('--C', type=float, help='collision stregnth')
    parser.add_argument('--gamma', type=float, help='collision kernel exponent')
    parser.add_argument('--d', type=int, help='dimension of velocity space')
    parser.add_argument('--N', type=int, default=12800, help='number of particles')
    parser.add_argument('--w', type=float, help='weight for particles')
    parser.add_argument('--B', type=int, default=1280, help='batch size for RBM')
    parser.add_argument('--seed', type=int, default=42, help='random seed for data generation')

    parser.add_argument('--i_dim', type=int, help='input dimension of MLP')
    parser.add_argument('--h_dim', type=int, help='hidden dimension of MLP')
    parser.add_argument('--o_dim', type=int, help='output dimension of MLP')
    parser.add_argument('--nTh', type=int, help='number of layers of MLP')
    parser.add_argument('--network', type=str, default='mlp', choices=['mlp', 'resnet'], help='network type')

    parser.add_argument('--loss', type=str, default='ISM', choices=['ESM', 'ISM', 'DSM'], help='score matching loss type')
    parser.add_argument('--lr1', type=float, default=1e-4, help='learning rate for explicit score matching')
    parser.add_argument('--tol', type=float, default=1e-4, help='Error tolerance for explicit score matching')
    parser.add_argument('--lr2', type=float, default=1e-4, help='learning rate for implicit score matching')
    parser.add_argument('--max_epoch', type=int, default=25, help='Maximum training Epochs for implicit score matching')

    args = parser.parse_args()
    return args
