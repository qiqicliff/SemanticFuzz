import torch

input_tensor = torch.tensor([5.0, -7.0, 9.0], dtype=torch.float64)
other_tensor = torch.tensor([2.0, 4.0, 3.0], dtype=torch.float64)

floor_result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
trunc_result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")

print("floor:", floor_result)
print("trunc:", trunc_result)

out_tensor = torch.empty(3, dtype=torch.float64)
torch.div(input_tensor, other_tensor, out=out_tensor)
print("out:", out_tensor)

true_result = torch.div(input_tensor, other_tensor)
print("true:", true_result)

print("floor dtype:", floor_result.dtype)
print("trunc dtype:", trunc_result.dtype)
negative_input = torch.tensor([-5.0, -7.0, -9.0], dtype=torch.float64)
negative_floor = torch.div(negative_input, other_tensor, rounding_mode="floor")
print("negative floor:", negative_floor)
