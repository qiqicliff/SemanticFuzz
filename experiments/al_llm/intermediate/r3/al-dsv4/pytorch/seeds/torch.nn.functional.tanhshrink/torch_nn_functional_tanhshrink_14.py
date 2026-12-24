import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, requires_grad=True)
output = F.tanhshrink(input_data)
print(output)

loss = output.sum()

loss.backward()
print(input_data.grad)
