import torch

x = torch.tensor([[float("nan"), 2.0], [4.0, 6.0], [8.0, float("nan")]])
result = torch.nanmean(x, dim=0)
expected = torch.tensor([6.0, 4.0])
assert torch.allclose(result, expected)
assert result.shape == (2,)
result = torch.nanmean(x, dim=1, keepdim=True)
assert result.shape == (3, 1)
assert torch.allclose(result[:, 0], torch.tensor([2.0, 5.0, 8.0]))
result = torch.nanmean(x, dim=0, dtype=torch.float64)
assert result.dtype == torch.float64
assert torch.allclose(result, expected.to(torch.float64))
out = torch.zeros(3)
y = torch.tensor([[1.0, float("nan")], [float("nan"), 5.0], [3.0, 7.0]])
returned = torch.nanmean(y, dim=1, out=out)
assert returned is out
assert torch.allclose(out, torch.tensor([1.0, 5.0, 5.0]))
assert torch.nanmean(torch.tensor([2.0, 4.0])).item() == 3.0
