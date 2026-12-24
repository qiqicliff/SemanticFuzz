import torch
input_data = torch.tensor([
    [float("nan"), 2.0, float("nan")],
    [4.0, float("nan"), 8.0]
])
result = torch.nanmean(
    input_data,
    dim=0,
    keepdim=True,
    dtype=torch.float64
)
expected = torch.tensor([[4.0, 2.0, 8.0]], dtype=torch.float64)
print("input:", input_data)
print("result:", result)
print("expected:", expected)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("matches:", torch.allclose(result, expected, equal_nan=True))
print("nan mask:", torch.isnan(result))
print("requires_grad:", result.requires_grad)
