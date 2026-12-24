import torch
values = torch.tensor([[float("nan"), 2.0, 6.0],
                       [4.0, float("nan"), 8.0]], dtype=torch.float32)
output = torch.empty(3, dtype=torch.float64)
returned = torch.nanmean(values, dim=0, keepdim=False, dtype=torch.float64, out=output)
assert returned is output
assert output.dtype == torch.float64
assert output.shape == (3,)
expected = torch.tensor([4.0, 2.0, 7.0], dtype=torch.float64)
assert torch.allclose(output, expected)
assert torch.allclose(returned, expected)
keep_result = torch.nanmean(values, dim=1, keepdim=True)
keep_expected = torch.tensor([[4.0], [6.0]], dtype=torch.float32)
assert keep_result.shape == (2, 1)
assert torch.allclose(keep_result, keep_expected)
assert torch.isfinite(keep_result).all()
print("dtype and out test passed")
print(output)
print(keep_result)
