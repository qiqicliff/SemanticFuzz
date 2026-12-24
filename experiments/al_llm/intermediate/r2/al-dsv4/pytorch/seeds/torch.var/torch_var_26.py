import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
dim = 0
correction = 1
keepdim = False
result = torch.var(input_data, dim=dim, correction=correction, keepdim=keepdim)
print("Input:")
print(input_data)
print("Variance with dim=0, correction=1, keepdim=False:")
print(result)
print("Shape:", result.shape)
expected = torch.tensor([4.5, 4.5, 4.5])
assert torch.allclose(result, expected)
print("Test passed.")
print("Done")
