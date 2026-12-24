import torch
a = torch.tensor([-3.0, 0.0, 5.0])
b = torch.tensor([2.0, 0.0, -2.0])
out = torch.empty_like(a)
returned = torch.logaddexp(a, b, out=out)
assert returned is out
assert torch.allclose(out, torch.log(torch.exp(a) + torch.exp(b)))
assert out.shape == a.shape
assert out.dtype == a.dtype
assert torch.isfinite(out).all()
assert torch.all(out >= torch.maximum(a, b))
assert torch.allclose(torch.logaddexp(a, b), torch.logaddexp(b, a))
assert torch.logaddexp(torch.tensor(0.0), torch.tensor(0.0)).item() > 0.69
assert torch.logaddexp(torch.tensor(-3.0), torch.tensor(2.0)).item() > 2.0
assert torch.logaddexp(torch.tensor(5.0), torch.tensor(-2.0)).item() > 5.0
assert torch.allclose(out[1], torch.tensor(torch.log(torch.tensor(2.0))))
assert torch.allclose(out, returned)
assert out.device == a.device
assert out.numel() == 3
assert torch.all(out > a)
assert torch.all(out > b)
assert torch.logaddexp(a, b).tolist()[0] > 2.0
assert torch.logaddexp(a, b).tolist()[2] > 5.0
assert not torch.isnan(out).any()
assert torch.logaddexp(a, b).shape == b.shape
