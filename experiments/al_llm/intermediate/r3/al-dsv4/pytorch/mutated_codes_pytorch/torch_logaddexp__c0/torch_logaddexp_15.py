import torch

x = torch.tensor([0.5, 1.5, 2.5])
y = torch.tensor([2.5, 1.5, 0.5])
result = torch.logaddexp(x, y)
print("Symmetric:", result)

out = torch.empty(3)
torch.logaddexp(x, y, out=out)
print("Out matches:", torch.allclose(result, out))

x2 = torch.randn(4, 4)
y2 = torch.randn(4, 4)
res2 = torch.logaddexp(x2, y2)
print("Random shape:", res2.shape)

x3 = torch.tensor(1.0)
y3 = torch.tensor(2.0)
res3 = torch.logaddexp(x3, y3)
print("0-dim:", res3)

print("Done")
print("Finished")
