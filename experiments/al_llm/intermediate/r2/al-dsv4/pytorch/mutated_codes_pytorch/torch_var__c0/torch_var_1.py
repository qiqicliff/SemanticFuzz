import torch

x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(x, dim=1, correction=0, keepdim=True)
print("result:", result)
print("shape:", result.shape)

out_tensor = torch.empty((2, 1))
torch.var(x, dim=1, correction=0, keepdim=True, out=out_tensor)
print("out_tensor:", out_tensor)

assert result.shape == (2, 1)
assert torch.allclose(result, out_tensor)

for i in range(result.shape[0]):
    print("row", i, result[i, 0].item())

print("flattened:", result.flatten().tolist())

print("done")
