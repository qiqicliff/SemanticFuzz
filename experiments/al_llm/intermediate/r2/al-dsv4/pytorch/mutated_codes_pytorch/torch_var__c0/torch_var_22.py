import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print("Input shape:", input_data.shape)

result = torch.var(input_data, dim=0, correction=1, keepdim=False)
print("Variance dim=0 correction=1 keepdim=False:")
print(result)

keepdim_result = torch.var(input_data, dim=1, correction=1, keepdim=True)
print("Variance dim=1 keepdim=True:")
print(keepdim_result)
print("Keepdim result shape:", keepdim_result.shape)

correction_result = torch.var(input_data, dim=0, correction=0, keepdim=False)
print("Variance correction=0:")
print(correction_result)

out_tensor = torch.empty(2)
torch.var(input_data, dim=1, correction=1, keepdim=False, out=out_tensor)
print("Out tensor result:")
print(out_tensor)
