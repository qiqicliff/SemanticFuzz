import torch
input_data = torch.tensor([[1.0, float("nan"), 3.0],
                           [4.0, 5.0, float("nan")]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
assert torch.allclose(result, expected)
assert result.shape == (2,)
regular_mean = torch.mean(input_data, dim=1)
assert torch.isnan(regular_mean).all()
masked_values = []
for row in input_data:
    valid = row[~torch.isnan(row)]
    masked_values.append(torch.mean(valid))
masked_result = torch.stack(masked_values)
assert torch.allclose(result, masked_result)
print(result)
print(result.dtype)
print(result.shape)
