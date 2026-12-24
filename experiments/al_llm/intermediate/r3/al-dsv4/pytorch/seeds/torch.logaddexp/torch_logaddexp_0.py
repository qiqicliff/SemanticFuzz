import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)
expected = torch.log(torch.exp(x) + torch.exp(y))
diff = torch.max(torch.abs(result - expected)).item()
print("result:", result)
print("expected:", expected)
print("max diff:", diff)
assert diff < 1e-6

for i in range(3):
    xi = x[i].item()
    yi = y[i].item()
    manual = torch.log(torch.exp(torch.tensor(xi)) + torch.exp(torch.tensor(yi)))
    print(i, manual.item())

print("shape:", result.shape)
print("dtype:", result.dtype)
print("requires_grad:", result.requires_grad)

print("done")
