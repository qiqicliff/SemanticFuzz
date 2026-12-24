import torch
input_data = torch.tensor([
    [1.0, float("nan"), 5.0],
    [float("nan"), 9.0, 13.0]
])
out = torch.empty((2, 1), dtype=torch.float32)
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=True,
    dtype=torch.float32,
    out=out
)
expected = torch.tensor([[3.0], [11.0]], dtype=torch.float32)
print("result:", result)
print("out:", out)
print("same_object:", result.data_ptr() == out.data_ptr())
print("expected:", expected)
print("matches:", torch.allclose(result, expected))
print("shape:", result.shape)
print("dtype:", result.dtype)
print("out_matches:", torch.allclose(out, expected))
