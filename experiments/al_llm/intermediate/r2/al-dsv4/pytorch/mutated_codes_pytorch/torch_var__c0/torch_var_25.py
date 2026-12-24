import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("Original tensor:")
print(input_data)

def compute_variance(t, dim, correction, keepdim):
    return torch.var(t, dim=dim, correction=correction, keepdim=keepdim)

result1 = compute_variance(input_data, 0, 1, False)
print("Result 1:")
print(result1)

result2 = compute_variance(input_data, 1, 0, True)
print("Result 2:")
print(result2)

out = torch.empty(2)
torch.var(input_data, dim=1, correction=1, keepdim=False, out=out)
print("Out result:")
print(out)

print("Done")
