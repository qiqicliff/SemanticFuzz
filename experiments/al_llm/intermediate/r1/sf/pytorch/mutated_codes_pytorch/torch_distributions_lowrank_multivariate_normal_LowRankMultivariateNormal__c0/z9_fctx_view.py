import torch as _fctx_T
import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)

sample = dist.sample()
assert sample.shape == loc.shape
assert sample.dtype == loc.dtype

log_prob = dist.log_prob(sample)
assert log_prob.shape == torch.Size()
assert not torch.isnan(log_prob).any()
assert not torch.isinf(log_prob).any()

mean = dist.mean
assert mean.shape == loc.shape
assert torch.allclose(mean, loc, atol=1e-6)

cov = dist.covariance_matrix
assert cov.shape == torch.Size([3, 3])
assert not torch.isnan(cov).any()
assert not torch.isinf(cov).any()

prec = dist.precision_matrix
assert prec.shape == torch.Size([3, 3])
assert not torch.isnan(prec).any()
assert not torch.isinf(prec).any()
for _nm, _v in list(globals().items()):
    if _nm.startswith('_fctx'):
        continue
    try:
        if _fctx_T.is_tensor(_v) and _v.numel() > 0:
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
