import torch
input_data = torch.tensor([[float("nan"), 10.0, 20.0],
                           [30.0, float("nan"), 50.0],
                           [60.0, 70.0, float("nan")]])
output = torch.empty((3, 1), dtype=torch.float32)
result = torch.nanmean(input_data, dim=1, keepdim=True,
                       dtype=torch.float32, out=output)
expected = torch.tensor([[15.0], [40.0], [65.0]])
assert result is output
assert torch.allclose(result, expected)
assert result.shape == (3, 1)
assert result.size(1) == 1
assert result.dtype == torch.float32
assert result.data_ptr() == output.data_ptr()
assert not torch.isnan(result).any()
print(result)
print("test_4_passed")
