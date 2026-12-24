import torch
import torch.nn.functional as F
input_data = torch.randn(3, 4, requires_grad=True)
output = F.softmax(input_data, dim=1)
loss = output.sum()
loss.backward()
print("Output shape:", output.shape)
print("Gradient shape:", input_data.grad.shape)
print("Gradient sample:", input_data.grad[0, :])
print("Output row sums:", output.sum(dim=1))
print("Done")
