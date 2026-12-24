import torch

x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
print("Input:")
print(x)

for correction in (0, 1):
    result = torch.var(x, dim=0, correction=correction, keepdim=False)
    print("correction", correction, "dim 0:")
    print(result)

keepdim_result = torch.var(x, dim=1, correction=1, keepdim=True)
print("keepdim True dim 1:")
print(keepdim_result)
print("Shape:", keepdim_result.shape)

out = torch.empty(3)
torch.var(x, dim=0, correction=1, keepdim=False, out=out)
print("out result:")
print(out)
