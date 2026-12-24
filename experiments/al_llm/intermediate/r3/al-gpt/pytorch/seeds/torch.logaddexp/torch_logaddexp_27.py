import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = torch.tensor([[2.0, 1.0], [4.0, 3.0]], requires_grad=True)
out = torch.empty_like(x)
returned = torch.logaddexp(x, y, out=out)
assert returned is out
assert out.shape == x.shape
assert torch.isfinite(out).all()
expected = torch.log(torch.exp(x.detach()) + torch.exp(y.detach()))
assert torch.allclose(out, expected)
assert out[0, 0] == out[0, 1]
assert out[1, 0] == out[1, 1]
assert torch.allclose(torch.logaddexp(x.detach(), y.detach()), out)
z = torch.tensor([0.0, 1.0, 2.0])
w = torch.tensor([1.0, 2.0, 3.0])
z_result = torch.logaddexp(z, w)
assert z_result.shape == z.shape
assert torch.all(z_result > w)
assert torch.allclose(torch.logaddexp(w, z), z_result)
print(out)
