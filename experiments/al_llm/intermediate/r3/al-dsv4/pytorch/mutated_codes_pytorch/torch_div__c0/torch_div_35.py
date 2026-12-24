import torch

input_tensor = torch.tensor([10, 20, 30], dtype=torch.int64)
other_tensor = torch.tensor([4, 5, 6], dtype=torch.int64)
out_tensor = torch.empty(3, dtype=torch.float32)
result = torch.div(input_tensor, other_tensor, out=out_tensor)
print("result:", result)
print("out_tensor:", out_tensor)
print("same object:", result is out_tensor)
assert result is out_tensor
assert torch.equal(out_tensor, torch.tensor([2.5, 4.0, 5.0], dtype=torch.float32))
print("out dtype:", out_tensor.dtype)
default_dtype = torch.get_default_dtype()
print("default dtype:", default_dtype)
assert out_tensor.dtype == default_dtype
another_input = torch.tensor([7.0, 8.0, 9.0])
another_other = torch.tensor([2.0, 4.0, 3.0])
another_out = torch.empty(3)
another_result = torch.div(another_input, another_other, out=another_out)
print("another_result:", another_result)
assert another_result is another_out
assert torch.equal(another_out, torch.tensor([3.5, 2.0, 3.0]))
print("ok")
