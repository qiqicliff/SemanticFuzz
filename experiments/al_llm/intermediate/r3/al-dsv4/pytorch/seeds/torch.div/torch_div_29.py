import torch

input_int = torch.tensor([7, -8, 9], dtype=torch.int64)
other_int = torch.tensor([2, 4, 3], dtype=torch.int64)
result = torch.div(input_int, other_int)

print("input_int:", input_int)
print("other_int:", other_int)
print("result:", result)
print("result dtype:", result.dtype)

default_dtype = torch.get_default_dtype()
print("default dtype:", default_dtype)

assert result.dtype == default_dtype
assert result[0].item() == 3.5
assert result[1].item() == -2.0
assert result[2].item() == 3.0
assert result.shape == (3,)

print("integer promotion ok")
assert result.is_floating_point()
print("done")
