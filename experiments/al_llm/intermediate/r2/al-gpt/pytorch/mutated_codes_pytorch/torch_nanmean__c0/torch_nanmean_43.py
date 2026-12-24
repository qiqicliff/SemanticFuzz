import torch
input_data = torch.tensor([[[1.0, float("nan")],
                            [3.0, 5.0]],
                           [[float("nan"), 7.0],
                            [9.0, 11.0]]])
result = torch.nanmean(input_data, dim=(1, 2), keepdim=False,
                       dtype=torch.float32)
expected = torch.tensor([3.0, 9.0], dtype=torch.float32)
assert torch.allclose(result, expected)
assert result.shape == (2,)
assert result.dtype == torch.float32
print(result)
print(result.tolist())
assert result[0].item() == 3.0
assert result[1].item() == 9.0
assert not torch.isnan(result).any()
assert result.numel() == 2
print("test_4_passed")
