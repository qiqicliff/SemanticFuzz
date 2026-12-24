import torch
input_data = torch.tensor([[[1.0, float("nan")],
                            [3.0, 5.0]],
                           [[7.0, 9.0],
                            [float("nan"), 11.0]]])
result = torch.nanmean(input_data, dim=2, keepdim=True,
                       dtype=torch.float32)
expected = torch.tensor([[[1.0], [4.0]],
                         [[8.0], [11.0]]], dtype=torch.float32)
assert torch.allclose(result, expected)
assert result.shape == (2, 2, 1)
assert result.dtype == torch.float32
assert result.size(2) == 1
assert result.size(0) == input_data.size(0)
assert result.size(1) == input_data.size(1)
print(result)
print(result.shape)
print("test_3_passed")
