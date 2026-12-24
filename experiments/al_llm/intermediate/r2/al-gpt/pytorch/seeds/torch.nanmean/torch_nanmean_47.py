import torch

x = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, float("nan")]])
result = torch.nanmean(x, dim=1)
expected = torch.tensor([2.0, 4.5])
assert torch.allclose(result, expected)
assert result.shape == (2,)
assert not torch.isnan(result).any()
result_keep = torch.nanmean(x, dim=1, keepdim=True)
assert result_keep.shape == (2, 1)
assert torch.allclose(result_keep.squeeze(1), expected)
result_dtype = torch.nanmean(x, dim=0, dtype=torch.float64)
assert result_dtype.dtype == torch.float64
assert torch.allclose(result_dtype, torch.tensor([2.5, 5.0, 3.0], dtype=torch.float64))
y = torch.tensor([float("nan"), 2.0, 6.0])
assert torch.nanmean(y).item() == 4.0
out = torch.empty(2)
returned = torch.nanmean(x, dim=1, out=out)
assert returned is out
assert torch.allclose(out, expected)
assert torch.nanmean(torch.tensor([float("nan")])).isnan()
