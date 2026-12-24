import torch
input_data = torch.tensor([[2.0, 4.0],
                           [6.0, 8.0],
                           [10.0, 12.0]])
result = torch.var(input_data, dim=1, correction=0, keepdim=True)
expected = torch.tensor([[1.0], [1.0], [1.0]])
print(result)
print(result.shape)
assert torch.allclose(result, expected)
assert result.shape == (3, 1)
row_means = torch.mean(input_data, dim=1, keepdim=True)
print(row_means)
assert torch.allclose(row_means, torch.tensor([[3.0], [7.0], [11.0]]))
result_no_dim = torch.var(input_data, dim=1, correction=1)
print(result_no_dim)
assert torch.allclose(result_no_dim, torch.tensor([2.0, 2.0, 2.0]))
assert result.is_contiguous()
print("program 2 passed")
