import torch
p = torch.tensor([0.25, 1.5, -2.0], dtype=torch.float64)
q = torch.tensor([0.75, -1.0, 3.0], dtype=torch.float64)
result = torch.logaddexp(p, q)
expected = torch.log(torch.exp(p) + torch.exp(q))
assert torch.allclose(result, expected)
assert result.dtype == torch.float64
assert result.shape == p.shape
assert torch.isfinite(result).all()
assert torch.all(result >= p)
assert torch.all(result >= q)
assert torch.allclose(result, torch.logaddexp(q, p))
assert torch.allclose(torch.logaddexp(p, p), p + torch.log(torch.tensor(2.0, dtype=p.dtype)))
assert torch.allclose(result[0], torch.tensor(torch.log(torch.exp(p[0]) + torch.exp(q[0])), dtype=p.dtype))
assert result[0].item() > 0.75
assert result[1].item() > 1.5
assert result[2].item() > 3.0
assert result.device == p.device
assert result.numel() == 3
assert torch.logaddexp(torch.tensor(1000.0), torch.tensor(999.0)).isfinite()
assert torch.logaddexp(torch.tensor(-1000.0), torch.tensor(-1001.0)).isfinite()
assert torch.allclose(torch.logaddexp(p, q), result)
assert result.ndim == 1
assert not torch.equal(result, torch.logsumexp(torch.stack((p, q)), dim=0))
assert torch.all(result > torch.maximum(p, q))
