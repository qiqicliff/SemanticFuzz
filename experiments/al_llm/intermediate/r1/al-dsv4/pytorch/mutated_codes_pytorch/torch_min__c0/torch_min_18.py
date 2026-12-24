import torch

x = torch.tensor([2.0, 1.0, 3.0], requires_grad=True)

result = torch.min(x, dim=0, keepdim=False)

result.values.backward()

print(x.grad)
print(result.indices)
print(result.values)

x_grad = x.grad.clone()
print(x_grad)
