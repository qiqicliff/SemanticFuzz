import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
assert torch.allclose(result, expected)
assert result.dtype == torch.float32
assert result.shape == input_tensor.shape

scalar_input = torch.tensor([3.0, 5.0, 7.0])
scalar_result = torch.div(scalar_input, 2)
scalar_expected = torch.tensor([1.5, 2.5, 3.5])
assert torch.allclose(scalar_result, scalar_expected)

broadcast_input = torch.tensor([[6.0], [12.0]])
broadcast_other = torch.tensor([2.0, 3.0, 4.0])
broadcast_result = torch.div(broadcast_input, broadcast_other)
broadcast_expected = torch.tensor([[3.0, 2.0, 1.5], [6.0, 4.0, 3.0]])
assert torch.allclose(broadcast_result, broadcast_expected)
print("true division tests passed")
