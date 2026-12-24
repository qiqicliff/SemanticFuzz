import torch
input_tensor = torch.tensor([7.0, -7.0, 8.5, -8.5])
other_tensor = torch.tensor([2.0, 2.0, 2.0, 2.0])
default_result = torch.div(input_tensor, other_tensor)
trunc_result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")
expected_default = torch.tensor([3.5, -3.5, 4.25, -4.25])
expected_trunc = torch.tensor([3.0, -3.0, 4.0, -4.0])
assert torch.allclose(default_result, expected_default)
assert torch.equal(trunc_result, expected_trunc)
assert trunc_result.dtype == torch.float32
assert default_result.shape == input_tensor.shape
for actual, expected in zip(trunc_result.tolist(), expected_trunc.tolist()):
    assert actual == expected
positive_values = input_tensor[input_tensor > 0]
negative_values = input_tensor[input_tensor < 0]
assert positive_values.numel() == 2
assert negative_values.numel() == 2
print(default_result)
print(trunc_result)
print("truncation behavior verified")
