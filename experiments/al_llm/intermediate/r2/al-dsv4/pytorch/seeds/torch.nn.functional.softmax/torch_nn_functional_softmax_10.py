import torch
import torch.nn.functional as F

input_data = torch.tensor([[2.0, 1.0, 0.5], [0.1, 0.2, 0.3]], dtype=torch.float32)
output = F.softmax(input_data, dim=1, _stacklevel=3)
log_output = F.log_softmax(input_data, dim=1)

print("Softmax:", output)
print("LogSoftmax:", log_output)
print("Exp(log_softmax):", torch.exp(log_output))
print("Close:", torch.allclose(output, torch.exp(log_output)))
