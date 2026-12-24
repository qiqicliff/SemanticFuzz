import torch

input_data = torch.tensor([
    [float("nan"), float("nan")],
    [2.0, 6.0],
    [float("nan"), 4.0]
])
output_data = torch.empty(3, dtype=torch.float32)
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=False,
    dtype=torch.float32,
    out=output_data
)

expected = torch.tensor([float("nan"), 4.0, 4.0])
assert result is output_data
assert result.shape == torch.Size([3])
assert torch.isnan(result[0])
assert torch.allclose(result[1:], expected[1:])
print("result:", result)
print("out contents:", output_data)
print("test passed")
