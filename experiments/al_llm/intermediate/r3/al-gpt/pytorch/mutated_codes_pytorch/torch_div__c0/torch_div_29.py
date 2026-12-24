import torch
numerators = torch.tensor([9, -9, 10, -10], dtype=torch.int32)
denominators = torch.tensor([4, 4, 3, 3], dtype=torch.int32)
output = torch.empty_like(numerators)
returned = torch.div(
    numerators,
    denominators,
    rounding_mode="trunc",
    out=output,
)
expected = torch.tensor([2, -2, 3, -3], dtype=torch.int32)
assert returned is output
assert torch.equal(output, expected)
assert torch.equal(returned, expected)
assert output.dtype == torch.int32
assert output.device == numerators.device
assert output.shape == numerators.shape
for index in range(output.numel()):
    assert output[index].item() == expected[index].item()
second_output = torch.empty_like(numerators)
torch.div(numerators, denominators, rounding_mode="trunc", out=second_output)
assert torch.equal(second_output, expected)
print(output)
print("out tensor behavior verified")
