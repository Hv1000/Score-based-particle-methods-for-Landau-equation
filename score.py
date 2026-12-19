import math
from pathlib import Path
import warnings

import torch
from torch.func import jacrev, vmap

import data
import model


class ScoreLandau:
    def __init__(self, v, args, network_factory=model.Network):
        device = getattr(args, "device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.args = args
        self.model_dir = Path(args.output) / "model"
        self.v = self._to_tensor(v)
        self.s_net = network_factory(args).to(self.device)
        self.jacobian = vmap(jacrev(self.s_net))
        optimizer_cls = {"Adam": torch.optim.Adam, "Adamax": torch.optim.Adamax}[args.optimizer]
        self.optimizer = optimizer_cls(self.s_net.parameters(), lr=args.lr_l2)

    def _to_tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def save_model(self, nt, final=False):
        self.model_dir.mkdir(parents=True, exist_ok=True)
        filename = "latest_s_net.pth" if final else f"model_step_{nt+1}.pth"
        torch.save(self.s_net.state_dict(), self.model_dir / filename)

    def train(self, loss_type=None):
        args, v = self.args, self.v
        loss_type = loss_type or args.loss_type
        if loss_type not in ("ESM", "ISM", "DSM"):
            raise ValueError(f"Unknown score loss: {loss_type}")

        self.optimizer.param_groups[0]["lr"] = args.lr_l2 if loss_type == "ESM" else args.lr_sm
        if loss_type == "ESM":
            return self._train_L2()

        for epoch in range(1, args.max_sm_epoch + 1):
            self.optimizer.zero_grad()
            if loss_type == "ISM":
                div = torch.einsum("bii->b", self.jacobian(v))
            else:
                # Each direction supplies a pair of opposite perturbations.
                xi = torch.randn(args.noise_sample, *v.shape, device=self.device)
                noise = args.noise_level * xi
                delta = self.s_net(v + noise) - self.s_net(v - noise)
                div = (delta * xi).sum(dim=-1).mean(dim=0) / (2 * args.noise_level)

            loss = (self.s_net(v).square().sum(dim=1) + 2 * div).mean()
            loss.backward()
            self.optimizer.step()
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, loss {loss.item():.5e}")

    def _train_L2(self):
        args = self.args
        s_ext = data.initial_score(self.v, args, args.t)
        denominator = s_ext.square().sum()
        epoch = 0
        while True:
            self.optimizer.zero_grad()
            loss = (self.s_net(self.v) - s_ext).square().sum() / denominator
            error = loss.item()
            if not math.isfinite(error):
                raise FloatingPointError("Non-finite explicit score loss.")
            if epoch and epoch % 1000 == 0:
                print(f"Epoch {epoch}, relative squared score error {error:.5e}")
            # Algorithm 1 tests Eq. (13) on the parameters used for the first step.
            if error <= args.tol:
                return error
            if epoch == args.max_l2_epoch:
                warnings.warn(f"ESM stopped after {epoch} epochs with loss {error:.5e} above tolerance.")
                return error
            loss.backward()
            self.optimizer.step()
            epoch += 1

    def collision_terms(self, v, s, jac):
        """Compute the Landau field and its divergence in particle order."""
        args = self.args
        n, d = v.shape
        if args.pairwise_computation == "RBM":
            batches = torch.randperm(n, device=v.device).split(args.rbm_batch_size)
        else:
            batches = (torch.arange(n, device=v.device),)

        field = torch.empty_like(v)
        div = v.new_empty(n)
        tr_jac = jac.diagonal(dim1=1, dim2=2).sum(dim=1)
        for j in batches:
            # Each query block interacts with every particle in its group.
            vj, sj = v[j], s[j]
            block = min(args.block_size, max(1, 4_000_000 // len(j)))
            for i in j.split(block):
                z = v[i, None, :] - vj
                ds = s[i, None, :] - sj
                zs = (z * ds).sum(dim=2)
                r2 = z.square().sum(dim=2)
                # Coincident particles contribute zero, even for the Coulomb kernel.
                factor = r2.masked_fill(r2 == 0, 1.0).pow(args.gamma / 2)
                field[i] = ((r2[..., None] * ds - zs[..., None] * z) * factor[..., None]).mean(dim=1)
                z_jac_z = (torch.bmm(z, jac[i]) * z).sum(dim=2)
                div[i] = ((r2 * tr_jac[i, None] - z_jac_z - (d - 1) * zs) * factor).mean(dim=1)
        return field, div

    @torch.no_grad()
    def update(self, v, f):
        """Return the updated particles and density, entropy rate and pre-step score."""
        args = self.args
        v = self._to_tensor(v)
        log_f = torch.as_tensor(f, dtype=torch.float64, device=self.device).log()
        s = self.s_net(v)
        jac = self.jacobian(v)
        field, div = self.collision_terms(v, s, jac)

        alpha = args.dt * args.C * args.w
        self.v = v - alpha * field
        log_f = log_f + alpha * div
        # Symmetry gives <s,field> = 1/2 <ds,A ds> over all ordered pairs.
        rate = (-args.C * args.w**2 * (s * field).sum(dim=1).mean()).item()
        return self.v.cpu().numpy(), log_f.exp().cpu().numpy(), rate, s.cpu().numpy()
