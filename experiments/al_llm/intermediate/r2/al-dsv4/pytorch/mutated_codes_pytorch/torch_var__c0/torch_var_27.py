import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
dim = 1
correction = 0
keepdim = True
result = torch.var(input_data, dim=dim, correction=correction, keepdim=keepdim)
print("Input:")
print(input_data)
print("Variance with dim=1, correction=0, keepdim=True:")
print(result)
print("Shape:", result.shape)
expected = torch.tensor([[0.6666666666666666], [0.6666666666666666]])
assert torch.allclose(result, expected)
print("Test passed.")
print("Done")
