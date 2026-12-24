import torch
import torch.nn.functional as F

input_data = torch.tensor([1.0, -2.0, 0.5], requires_grad=True)
output = F.tanhshrink(input_data)
loss = output.sum()
loss.backward()
expected_grad = 1 - (1 - torch.tanh(input_data) ** 2)
assert torch.allclose(input_data.grad, expected_grad)
print(output.detach().numpy())
print(input_data.grad)
