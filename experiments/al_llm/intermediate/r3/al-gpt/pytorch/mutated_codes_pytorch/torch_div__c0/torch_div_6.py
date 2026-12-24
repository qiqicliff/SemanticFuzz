import torch
torch.set_default_dtype(torch.float32)
input_tensor = torch.tensor([12, 20, 35], dtype=torch.int64)
other_tensor = torch.tensor([3, 4, 5], dtype=torch.int16)
output_tensor = torch.empty(3, dtype=torch.float32)
returned = torch.div(input_tensor, other_tensor, out=output_tensor)
assert returned is output_tensor
assert output_tensor.dtype == torch.float32
assert output_tensor.shape == (3,)
assert torch.allclose(output_tensor, torch.tensor([4.0, 5.0, 7.0]))
output_tensor.fill_(-1.0)
torch.div(input_tensor, other_tensor, out=output_tensor)
assert torch.allclose(output_tensor, torch.tensor([4.0, 5.0, 7.0]))
assert output_tensor.dtype == torch.float32
scalar_output = torch.empty((), dtype=torch.float32)
scalar_returned = torch.div(torch.tensor(9), torch.tensor(4), out=scalar_output)
assert scalar_returned is scalar_output
assert scalar_output.dtype == torch.float32
assert scalar_output.item() == 2.25
float_input = torch.tensor([1.5, 2.5])
float_other = torch.tensor([0.5, 0.5])
float_output = torch.empty(2, dtype=torch.float32)
torch.div(float_input, float_other, out=float_output)
assert torch.allclose(float_output, torch.tensor([3.0, 5.0]))
