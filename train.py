import torch
import data_utils as data
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


''' training score network'''
def train(net, v, args):
    w = torch.tensor([args.w]).to(device)
    if args.loss == 'ESM':
        print('use explicit score matching')
        s_ext = data.initial_score(v, args).to(device)
        optimizer = torch.optim.Adamax(net.parameters(), lr=args.lr1)
        L2_loss = 1
        epoch = 0
        while L2_loss > args.tol:
            optimizer.zero_grad()
            s = net(v)
            loss = torch.sum((s - s_ext)**2) / torch.sum(s_ext**2)
            loss.backward()
            optimizer.step()
            epoch += 1
            L2_loss = loss.item()

            if epoch % 1000 == 0:
                jac_s = torch.vmap(torch.func.jacrev(net))(v)
                div_s = torch.einsum('bii->b', jac_s)
                ISM_loss = w * torch.mean(torch.sum(s**2, dim=1) + 2*div_s)
                print(f"Epoch: {epoch}, L2 Loss: {L2_loss:.5e}, ISM loss:{ISM_loss.item():.5e}")
                
    elif args.loss == 'ISM':
        print('use implicit score matching')
        optimizer = torch.optim.Adamax(net.parameters(), lr=args.lr2)
        for epoch in range(args.max_epoch):
            optimizer.zero_grad()
            
            s = net(v)
            jac_s = torch.vmap(torch.func.jacrev(net))(v)
            div_s = torch.einsum('bii->b', jac_s)
            loss = w * torch.mean(torch.sum(s**2, dim=1) + 2*div_s)
            
            loss.backward()
            optimizer.step()            
                
            if (epoch + 1) % 10 == 0:
                print(f"Epoch: {epoch+1}, ISM Loss: {loss.item():.5e}")
    
        
''' ODE for updating particles and densities'''
def odefunc(net, v, args):
    w = torch.tensor([args.w]).to(device)
    s = net(v)                                             # (N, d)
    # Pairwise differences
    v_diff = v[:, None, :] - v[None, :, :]                  # (N, N, d)
    s_diff = s[:, None, :] - s[None, :, :]                  # (N, N, d)
    # Norms
    r = torch.linalg.vector_norm(v_diff, ord=2, dim=2)      # (N, N)
    r2 = r * r       
    r_clamp = r.clamp_min(1e-8)                             # (N, N)
    r_gamma = r_clamp.pow(args.gamma)                       # (N, N)
    
    # ---------- dv ----------
    vdot_s = (v_diff * s_diff).sum(dim=2)                   # (N, N)
    As_diff = (r2[..., None] * s_diff - vdot_s[..., None] * v_diff) * r_gamma[..., None]  # (N, N, d)
    dv = w * As_diff.mean(dim=1)  # (N, d)

    # ---------- dl ----------
    s_jac = torch.vmap(torch.func.jacrev(net))(v)           # (N, d, d)
    tr_sjac = s_jac.diagonal(dim1=1, dim2=2).sum(dim=1)     # (N,)
    vs_jac = torch.einsum('njk,nkl->njl', v_diff, s_jac)    # (N, N, d)
    vs_jac_v = (vs_jac * v_diff).sum(dim=2)                 # (N, N)
    dl1 = ((r2 * tr_sjac[:, None] - vs_jac_v) * r_gamma).mean(dim=1)     # (N,)
    dl2 = (args.d - 1) * (vdot_s * r_gamma).mean(dim=1)     # (N,)
    dl = w * (dl1 - dl2) 

    return dv, dl

    
'''RK1 solver'''
def stepRK1(net, v, f, args):
    dt = torch.tensor([args.dt]).to(device)
    C = torch.tensor([args.C]).to(device)
    
    dv, dl = odefunc(net, v, args)
    v = v - dt * C * dv
    f = f / (torch.exp(-dt * C * dl) + 1e-8)
    return v, f

''' random batch method'''
def updateRBM(net, v, f, args):
    with torch.no_grad():
        v_new = torch.empty_like(v)
        f_new = torch.empty_like(f)

        idx_batch = torch.utils.data.DataLoader(torch.arange(v.shape[0]), batch_size=args.B, shuffle=True)

        for idx in idx_batch:
            v_batch = v[idx]
            f_batch = f[idx]
            v_batch_new, f_batch_new = stepRK1(net, v_batch, f_batch, args)
            v_new[idx] = v_batch_new
            f_new[idx] = f_batch_new

    return v_new.detach().cpu().numpy(), f_new.detach().cpu().numpy()