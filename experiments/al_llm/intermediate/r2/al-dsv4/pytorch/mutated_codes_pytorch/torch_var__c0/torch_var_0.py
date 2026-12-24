import torch

def compute_variance(tensor, dim):
    return torch.var(tensor, dim=dim, correction=1, keepdim=False)

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = compute_variance(input_data, 0)
print("result:", result)

expected = torch.tensor([4.5, 4.5, 4.5])
print("match:", torch.allclose(result, expected))

other_data = torch.tensor([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]])
other_result = compute_variance(other_data, 0)
print("other_result:", other_result)

for val in other_result:
    print("value:", val.item())

print("done")
