import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0], requires_grad=True)

try:
    result = torch.special.i0e(input_data)
except Exception:
    pass

try:
    loss = result.sum()
    torch.autograd.backward(loss)
except Exception:
    pass
