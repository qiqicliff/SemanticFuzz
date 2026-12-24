import torch
input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
for i in range(3):
    for j in range(4):
        real_val = output_tensor[i, j, 0]
        imag_val = output_tensor[i, j, 1]
        expected = input_tensor[i, j]
        assert real_val == expected.real
        assert imag_val == expected.imag
print("All assertions passed")
