import torch
import numpy as np
import matplotlib.pyplot as plt
from arguments import parse_arguments
import data_utils as data
import model
import train
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def plot_bkw2d_density(v, args):
    ## kernel density estimation
    L = 4
    Nr = 100
    h = 2*L/Nr
    V0 = np.linspace(-L+h/2,L-h/2,Nr)
    VX, VY = np.meshgrid(V0, V0)
    V_mesh = np.hstack((VX.flatten()[:,None], VY.flatten()[:,None]))
    
    f_kde = data.kde(v, V_mesh, eps=0.12)
    f_kde = f_kde.reshape(Nr, Nr)
    f_ext = data.initial_density(V_mesh, args)
    f_ext = f_ext.reshape(Nr, Nr)

    fig = plt.figure(1, figsize=(10, 5))
    fig.subplots_adjust(wspace=0.25, hspace=0.4)

    plt.subplot(122)
    plt.plot(V0, f_ext[49,:], '--', linewidth=3)
    plt.plot(V0, f_kde[49,:], '-*', linewidth=2, markersize=4)
    plt.xlabel('$v_x$', fontsize=16)
    plt.title('$f(v_x, 0), t=1$', fontsize=16)
    plt.legend(['analytical', 'score-based particle'], fontsize=12)


    plt.subplot(122)
    plt.plot(V0, f_ext[:,49], '--', linewidth=3)
    plt.plot(V0, f_kde[:,49], '-*', linewidth=2, markersize=4)
    plt.xlabel('$v_y$', fontsize=16)
    plt.title('$f(0, v_y), t=1$', fontsize=16)
    plt.legend(['analytical', 'score-based particle'], fontsize=12)

    plt.savefig('result/bkw_2d_kde.png', bbox_inches='tight', dpi=300)



def main():
    args = parse_arguments()
    
    Nt = int((args.T - args.t_0) / args.dt)

    ## initial data
    v = data.initial_sampling(args)
    f = data.initial_density(v, args)

    V = np.empty((Nt+1, args.N, args.d)) ## particle list
    F = np.empty((Nt+1, args.N)) ## density list
    E = np.empty(Nt+1) ## energy list
    H = np.empty(Nt+1) ## entropy list
    V[0] = v
    F[0] = f
    E[0] = args.w * np.mean(np.sum(v**2, axis=1), axis=0)
    H[0] = args.w * np.mean(np.log(f))

    for nt in range(Nt):
        args.t = args.t_0 + nt * args.dt
        print(f"current time t={args.t}")

        v = torch.tensor(v).float().to(device)
        f = torch.tensor(f).float().to(device)

        ## training
        if nt==0:
            args.loss = 'ESM'
            net = model.MLP(args).to(device)
            train.train(net, v, args)
        else:
            args.loss = 'ISM'
            net = torch.load(f"model/model_{nt}.pth", map_location='cuda', weights_only=False)
            train.train(net, v, args)

        ## save trained model
        torch.save(net, f"model/model_{nt+1}.pth")
        
        ## update particles and densities by RBM
        v, f = train.updateRBM(net, v, f, args)

        ## save data
        V[nt+1] = v
        E[nt+1] = args.w * np.mean(np.sum(v**2, axis=1), axis=0)
        F[nt+1] = f
        H[nt+1] = args.w * np.mean(np.log(f))

    np.save('result/particles.npy', V)
    np.save('result/density.npy', F)
    np.save('result/energy.npy', E)
    np.save('result/entropy.npy', H)



if __name__ == '__main__':
    main()

## How to run in command line:
## python main.py --examples bkw_2d --T 1 --t_0 0.0 --dt 0.01 --C 0.0625 --gamma 0 --d 2 --N 12800 --w 1 --B 1280 --network 'mlp' --i_dim 2 --h_dim 32 --o_dim 2 --nTh 5 --lr1 1e-3 --tol 1e-4 --lr2 1e-4 --max_epoch 25