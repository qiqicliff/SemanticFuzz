import torch
input_tensor = torch.tensor([0, 1, 127, 128, 254, 255], dtype=torch.uint8)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([255, 254, 128, 127, 1, 0], dtype=torch.uint8)
assert torch.equal(result, expected)
assert result.dtype == torch.uint8
out = torch.empty_like(input_tensor)
returned = torch.bitwise_not(input_tensor, out=out)
assert returned is out
assert torch.equal(out, expected)
all_values = torch.arange(256, dtype=torch.int64).to(torch.uint8)
all_results = torch.bitwise_not(all_values)
reference = (255 - all_values.to(torch.int64)).to(torch.uint8)
assert torch.equal(all_results, reference)
assert torch.equal(torch.bitwise_not(all_results), all_values)
print("uint8 tests passed")
