import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)
print("Output:", output)
print("Row sums:", output.sum(dim=1))
print("Max:", output.max(dim=1).values)
print("Argmax:", output.argmax(dim=1))
print("Shape:", output.shape)
assert torch.allclose(output.sum(dim=1), torch.tensor([1.0, 1.0]))
print("Assertion passed")
