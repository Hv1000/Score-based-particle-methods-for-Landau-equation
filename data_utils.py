import numpy as np
import torch
from sklearn.neighbors import KernelDensity
from arguments import parse_arguments
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def initial_sampling(args):
    args = parse_arguments()
    if args.examples == 'bkw_2d':
        return sampling_bkw2d(args.N, args.seed)
    elif args.examples == 'bkw_3d':
        return sampling_bkw3d(args.N, args.seed)
    elif args.examples == 'coulomb_2d':
        u1=np.array([[-2.0, 1.0]])
        u2=np.array([[0.0, -1.0]])
        sigma=1.0
        return sampling_coulomb_2d(args.N, args.d, u1, u2, sigma, args.seed)
    elif args.examples == 'coulomb_3d':
        S=10
        sigma=0.3
        return sampling_coulomb_3d(args.N, S, sigma, args.seed)
    
def initial_density(v, args):
    if args.examples == 'bkw_2d':
        D=1/2
        return f_bkw(args.t_0, v, args.d, args.C, D)
    elif args.examples == 'bkw_3d':
        D=1
        return f_bkw(args.t_0, v, args.d, args.C, D)
    elif args.examples == 'coulomb_2d':
        u1=np.array([[-2.0, 1.0]])
        u2=np.array([[0.0, -1.0]])
        sigma=1.0
        return f_coulomb_2d(v, u1, u2, sigma)
    elif args.examples == 'coulomb_3d':
        S=10
        sigma=0.3
        return f_coulomb_3d(v, sigma, S)
    

def initial_score(v, args):
    if args.examples == 'bkw_2d':
        D=torch.tensor([1/2]).to(device)
        t=torch.tensor([args.t_0]).to(device)
        d=torch.tensor([args.d]).to(device)
        C=torch.tensor([args.C]).to(device)
        return score_bkw(t, v, d, C, D)
    elif args.examples == 'bkw_3d':
        D=torch.tensor([1]).to(device)
        t=torch.tensor([args.t_0]).to(device)
        d=torch.tensor([args.d]).to(device)
        C=torch.tensor([args.C]).to(device)
        return score_bkw(t, v, d, C, D)
    elif args.examples == 'coulomb_2d':
        u1=torch.tensor([[-2.0, 1.0]]).to(device)
        u2=torch.tensor([[0.0, -1.0]]).to(device)
        sigma=torch.tensor([1.0]).to(device)
        return score_coulomb_2d(v, u1, u2, sigma)
    elif args.examples == 'coulomb_3d':
        S=torch.tensor([10.0]).to(device)
        sigma=torch.tensor([0.3]).to(device)
        return score_coulomb_3d(v, sigma, S)
    

def kde(v, v_grid, eps): ## kernel density estimation
    kde = KernelDensity(kernel='gaussian', bandwidth=eps).fit(v)
    f_kde = np.exp(kde.score_samples(v_grid))
    return f_kde

################################################################################## initial sampling

def sampling_bkw2d(nex, seed=None):
    if seed is not None:
        np.random.seed(seed)

    mean_prop=np.sqrt(3/2)
    std_prop=np.sqrt(0.5)
    M=0.45

    def target_dist(r):
        return (r**3) * np.exp(-r**2) if r > 0 else 0.0

    def prop_dist(r, mean, std):
        return np.exp(-((r - mean) ** 2) / (2.0 * std**2))

    def prop_sampling(mean, std):
        return np.random.normal(loc=mean, scale=std)

    def rejection_sampling(n, mean, std, M):
        accepted = []
        while len(accepted) < n:
            r = prop_sampling(mean, std)
            denom = M * prop_dist(r, mean, std)
            if denom <= 0:
                continue
            accept_prob = target_dist(r) / denom
            if np.random.rand() < accept_prob:
                accepted.append(r)
        return np.asarray(accepted)
    
    r = rejection_sampling(nex, mean_prop, std_prop, M)[:, None]
    theta = 2*np.pi * np.random.rand(nex, 1)
    v_x = r * np.cos(theta)
    v_y = r * np.sin(theta)
    samples = np.hstack(( v_x,  v_y))
    return samples


def sampling_bkw3d(nex, seed=None):
    if seed is not None:
        np.random.seed(seed)

    mean_prop=1.54
    std_prop=np.sqrt(0.5)
    M=0.45

    def target_dist(r):
        t_0 = 5.5
        K = 1 - np.exp(-1/6*t_0)
        P = (5*K - 3) / (2*K)
        Q = (1-K) / (2*K**2)
        f = np.exp(-r**2/(2*K)) * (P + Q*r**2) * r**2
        return f if r > 0 else 0.0

    def prop_dist(r, mean, std):
        return np.exp(-((r - mean) ** 2) / (2.0 * std**2))

    def prop_sampling(mean, std):
        return np.random.normal(loc=mean, scale=std)

    def rejection_sampling(n, mean, std, M):
        accepted = []
        while len(accepted) < n:
            r = prop_sampling(mean, std)
            denom = M * prop_dist(r, mean, std)
            if denom <= 0:
                continue
            accept_prob = target_dist(r) / denom
            if np.random.rand() < accept_prob:
                accepted.append(r)
        return np.asarray(accepted)
    
    r = rejection_sampling(nex, mean_prop, std_prop, M)[:, None]

    phi = 2 * np.pi * np.random.rand(nex, 1)
    theta = np.arccos(1 - 2 * np.random.rand(nex, 1))

    v_x = r * np.sin(theta) * np.cos(phi)
    v_y = r * np.sin(theta) * np.sin(phi)
    v_z = r * np.cos(theta)
    samples = np.hstack((v_x, v_y, v_z))
    return samples


def sampling_coulomb_2d(nex, d, u1, u2, sigma, seed=None):
    if seed is not None:
        np.random.seed(seed)

    z = np.random.randn(nex, d)
    prob = np.random.rand(nex)
    use_u1 = prob <= 0.5

    means = np.where(use_u1[:, None], u1, u2)
    samples = sigma * z + means
    return samples


def sampling_coulomb_3d(nex, S, sigma, seed=None):
    if seed is not None:
        np.random.seed(seed)

    mean = sigma
    var = sigma**2 / (2 * S)
    mean_prop = 0.328
    covering_const = 0.11

    def target_dist(r):
        return np.where(r > 0, r**2 * np.exp(-(r - mean)**2 / (2 * var)), 0.0)

    def proposal_dist(r):
        return np.exp(-(r - mean_prop)**2 / (2 * var))

    samples_r = []
    batch_size = max(1000, 10 * nex)
    while len(samples_r) < nex:
        r_prop = np.random.normal(loc=mean_prop, scale=np.sqrt(var), size=batch_size)
        u = np.random.rand(batch_size)
        accept_ratio = target_dist(r_prop) / (covering_const * proposal_dist(r_prop))
        accepted = r_prop[u < accept_ratio]
        samples_r.extend(accepted.tolist())

    r = np.array(samples_r[:nex])[:, None]
    phi = 2 * np.pi * np.random.rand(nex, 1)
    theta = np.arccos(1 - 2 * np.random.rand(nex, 1))

    v_x = r * np.sin(theta) * np.cos(phi)
    v_y = r * np.sin(theta) * np.sin(phi)
    v_z = r * np.cos(theta)
    samples = np.hstack((v_x, v_y, v_z))
    return samples

########################################################## initial distribution

def f_bkw(t, v, d, C, D):
    K = 1 - np.exp(-2*C*(d-1)*t) * D
    P = ((d+2)*K - d) / (2*K)
    Q = (1-K) / (2*K**2)
    norm = np.sum(v**2, axis=1)
    f = 1/((2*np.pi*K)**(d/2)) * np.exp(-norm/(2*K)) * (P + Q*norm)
    return f

def score_bkw(t, v, d, C, D):
    K = 1 - torch.exp(-2*C*(d-1)*t) * D
    P = ((d+2)*K - d) / (2*K)
    Q = (1-K) / (2*K**2)
    norm = torch.sum(v**2, dim=1, keepdim=True) 
    score = (-1/K + 2*Q / (P + Q*norm)) * v
    return score

def f_coulomb_2d(v, u1, u2, sigma):
    f1 = np.exp(-np.sum((v-u1)**2, axis=1) / (2*sigma**2)) / (2*np.pi*sigma**2)
    f2 = np.exp(-np.sum((v-u2)**2, axis=1) / (2*sigma**2)) / (2*np.pi*sigma**2)
    f = 1/2 * f1 + 1/2 * f2
    return f

def score_coulomb_2d(v, u1, u2, sigma):
    score1 = -(v - u1) / (sigma**2)
    score2 = -(v - u2) / (sigma**2)
    f1 = torch.exp(-torch.sum((v-u1)**2, axis=1, keepdims=True) / (2*sigma**2)) 
    f2 = torch.exp(-torch.sum((v-u2)**2, axis=1, keepdims=True) / (2*sigma**2))
    score = (score1 * f1 + score2 * f2) / (f1 + f2)
    return score
    
def f_coulomb_3d(v, sigma, S):
    norm = np.linalg.norm(v, ord=2, axis=1)
    f = 1/S**2 * np.exp(-S*(norm-sigma)**2/sigma**2)
    return f

def score_coulomb_3d(v, sigma, S):
    norm = torch.norm(v, dim=1, keepdim=True)
    score = 2*S/(sigma**2) * (sigma/norm-1) * v
    return score