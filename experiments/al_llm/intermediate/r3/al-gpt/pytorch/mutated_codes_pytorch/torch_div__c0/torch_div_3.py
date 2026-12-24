import torch

input_tensor = torch.tensor([[6.0], [12.0]], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
out_tensor = torch.empty((2, 3), dtype=torch.float32)
result = torch.div(input_tensor, other_tensor, out=out_tensor)
expected = torch.tensor([[3.0, 2.0, 1.5], [6.0, 4.0, 3.0]])
assert result is out_tensor
assert torch.allclose(out_tensor, expected)
assert out_tensor.shape == (2, 3)

second_input = torch.tensor([9.0, 16.0, 25.0])
second_other = torch.tensor([3.0, 4.0, 5.0])
second_out = torch.zeros(3)
second_result = torch.div(second_input, second_other, out=second_out)
assert second_result is second_out
assert torch.allclose(second_out, torch.tensor([3.0, 4.0, 5.0]))
assert torch.isfinite(second_out).all()
print("out parameter tests passed")
