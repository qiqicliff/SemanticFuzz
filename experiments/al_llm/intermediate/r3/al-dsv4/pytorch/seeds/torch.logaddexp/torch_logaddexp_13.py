import torch

x = torch.tensor([0.0, 1.0, 2.0])
y = torch.tensor([[0.0], [1.0], [2.0]])
result = torch.logaddexp(x, y)
print("Broadcast result shape:", result.shape)
print(result)

out = torch.empty(3, 3)
torch.logaddexp(x, y, out=out)
print("Out tensor:")
print(out)

a = torch.tensor([1.0, 2.0])
b = torch.tensor([3.0, 4.0])
out2 = torch.empty(2)
torch.logaddexp(a, b, out=out2)
print("Out2:", out2)

expected = torch.logaddexp(a, b)
print("Expected:", expected)
print("All close:", torch.allclose(out2, expected))
print("Done")
