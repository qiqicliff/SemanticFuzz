import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)
row_sums = output.sum(dim=1)
assert torch.allclose(row_sums, torch.ones(2))
assert torch.all((output >= 0) & (output <= 1))
column_output = F.softmax(input_data, dim=0)
assert torch.allclose(column_output.sum(dim=0), torch.ones(3))
log_output = F.log_softmax(input_data, dim=1)
loss = F.nll_loss(log_output, torch.tensor([2, 1]))
assert torch.isfinite(loss)
