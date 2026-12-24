import torch
input_data = torch.tensor([[float("nan"), float("nan")],
                           [float("nan"), float("nan")]])
output = torch.empty(2, dtype=torch.float32)
result = torch.nanmean(input_data, dim=1, keepdim=False,
                       dtype=torch.float32, out=output)
assert result is output
assert result.shape == (2,)
assert torch.isnan(result).all()
print(result)
print(result.dtype)
print(result.shape)
assert torch.isnan(output[0])
assert torch.isnan(output[1])
assert output.data_ptr() == result.data_ptr()
assert result.numel() == 2
print("test_3_passed")
