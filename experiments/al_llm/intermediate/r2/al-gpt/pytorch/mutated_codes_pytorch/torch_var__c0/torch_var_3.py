import torch
input_data = torch.tensor([[3.0, 7.0, 11.0, 15.0],
                           [5.0, 9.0, 13.0, 17.0]])
result = torch.var(input_data, dim=0, correction=0, keepdim=True)
expected = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
print(result)
print(result.shape)
assert torch.allclose(result, expected)
assert result.shape == (1, 4)
out_tensor = torch.zeros_like(result)
torch.var(input_data, dim=0, correction=0, keepdim=True,
          out=out_tensor)
assert torch.allclose(out_tensor, result)
column_means = torch.mean(input_data, dim=0, keepdim=True)
print(column_means)
assert torch.allclose(column_means,
                      torch.tensor([[4.0, 8.0, 12.0, 16.0]]))
result_last = torch.var(input_data, dim=-1, correction=1)
print(result_last)
assert torch.allclose(result_last, torch.tensor([26.6667, 26.6667]),
                      atol=1e-3)
print("program 4 passed")
