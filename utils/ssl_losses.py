import torch
import torch.nn as nn
import torch.distributed as dist


class AllReduce(torch.autograd.Function):
    """Reduce layer for distributed training"""
    @staticmethod
    def forward(ctx, x):
        if (
            dist.is_available()
            and dist.is_initialized()
            and (dist.get_world_size() > 1)
        ):
            x = x.contiguous() / dist.get_world_size()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return grads


class SIGReg(torch.nn.Module):
    """SIGReg loss for LeJEPA - adapted for SRH data

    Based on https://github.com/rbalestr-lab/lejepa/blob/main/MINIMAL.md
    Fixed: t_max and dt are now consistent (both use t_max=5 for broader coverage).
    Added DDP support via AllReduce.
    """
    def __init__(self, knots=17, t_max=5.0, num_slices=1024):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), self.num_slices, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t

        x_t_cos = x_t.cos().mean(-3)
        x_t_sin = x_t.sin().mean(-3)
        avg_cos = AllReduce.apply(x_t_cos)
        avg_sin = AllReduce.apply(x_t_sin)

        err = (avg_cos - self.phi).square() + avg_sin.square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()
