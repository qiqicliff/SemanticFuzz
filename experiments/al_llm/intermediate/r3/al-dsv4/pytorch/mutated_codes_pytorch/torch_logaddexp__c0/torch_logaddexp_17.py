import torch

def run_broadcast(a, b):
    out = torch.empty(torch.broadcast_shapes(a.shape, b.shape), dtype=torch.float64)
    torch.logaddexp(a, b, out=out)
    expected = torch.log(torch.exp(a) + torch.exp(b))
    assert torch.allclose(out, expected)
    return out

a = torch.tensor([[1.0, 2.0, 3.0]])
b = torch.tensor([[4.0], [5.0]])
res = run_broadcast(a, b)
print(res)
print(res.shape)
assert res.shape == (2, 3)

c = torch.tensor([0.0, -1.0, -2.0])
d = torch.tensor([0.0, 0.0, 0.0])
res2 = run_broadcast(c, d)
print(res2)
print(res2.shape)
print(res2.dtype)
assert res2.dtype == torch.float64
