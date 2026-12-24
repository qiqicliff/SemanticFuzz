import torch
import torch.nn.functional as F

x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
y = F.softmax(x, dim=2)

log_y = torch.log(y)
log_y_expected = F.log_softmax(x, dim=2)
assert log_y.shape == x.shape
assert torch.allclose(log_y, log_y_expected)
print(log_y)
