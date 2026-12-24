import torch

x = torch.tensor([[[1.0, float("nan")], [3.0, 5.0]], [[float("nan"), 7.0], [9.0, 11.0]]])
result = torch.nanmean(x, dim=2)
expected = torch.tensor([[1.0, 4.0], [7.0, 10.0]])
assert torch.allclose(result, expected)
assert result.shape == (2, 2)
result = torch.nanmean(x, dim=(0, 2), keepdim=True)
assert result.shape == (1, 2, 1)
assert torch.allclose(result.flatten(), torch.tensor([4.0, 7.0]))
result = torch.nanmean(x, dim=1, dtype=torch.float64)
assert result.dtype == torch.float64
assert torch.allclose(result, torch.tensor([[2.0, 5.0], [9.0, 9.0]], dtype=torch.float64), equal_nan=True)
out = torch.empty(2, 2)
returned = torch.nanmean(x, dim=2, out=out)
assert returned is out
assert torch.allclose(out, expected)
all_nan = torch.tensor([[float("nan"), float("nan")]])
assert torch.nanmean(all_nan, dim=1).isnan().all()
