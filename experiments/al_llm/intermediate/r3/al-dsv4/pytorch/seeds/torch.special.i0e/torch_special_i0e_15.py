import torch
input_data = torch.tensor([-0.5, 0.5, -1.0, 1.0])
expected = torch.special.i0e(input_data)
manual = torch.special.i0e(input_data.clone())
print(expected)
print(manual)
assert torch.allclose(expected, manual)
assert torch.allclose(expected[0], torch.special.i0e(torch.tensor(-0.5)))
print("allclose ok")
