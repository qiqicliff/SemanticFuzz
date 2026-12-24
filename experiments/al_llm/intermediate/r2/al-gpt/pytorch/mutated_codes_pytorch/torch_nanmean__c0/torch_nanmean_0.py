import torch
input_data = torch.tensor([
    [1.0, float("nan"), 3.0],
    [4.0, 5.0, float("nan")]
])
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=False,
    dtype=torch.float32
)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
print("input:", input_data)
print("result:", result)
print("expected:", expected)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("matches:", torch.allclose(result, expected))
print("finite:", torch.isfinite(result))
