import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])

try:
    result = torch.special.i0e(input_data)
    torch.save(result, 'i0e_temp.pt')
except Exception:
    pass

try:
    loaded = torch.load('i0e_temp.pt')
    result2 = torch.special.i0e(loaded)
except Exception:
    pass
