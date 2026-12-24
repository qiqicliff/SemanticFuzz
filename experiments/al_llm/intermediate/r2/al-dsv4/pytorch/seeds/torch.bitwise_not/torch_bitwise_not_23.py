import torch
input_tensor = torch.tensor([0, 127, -128], dtype=torch.int8)
expected = torch.tensor([-1, -128, 127], dtype=torch.int8)
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("expected:", expected)
print("result:", result)
print("dtype:", result.dtype)
assert result.dtype == torch.int8
assert torch.equal(result, expected)
uint_input = torch.tensor([0, 1, 255], dtype=torch.uint8)
uint_result = torch.bitwise_not(uint_input)
print("uint input:", uint_input)
print("uint result:", uint_result)
assert uint_result.dtype == torch.uint8
assert uint_result.tolist() == [255, 254, 0]
