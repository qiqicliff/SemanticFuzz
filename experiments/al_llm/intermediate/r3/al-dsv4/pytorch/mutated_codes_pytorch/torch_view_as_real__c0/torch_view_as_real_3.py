import torch
real = torch.tensor([1.0, -2.0, 3.5])
imag = torch.tensor([0.5, 4.0, -1.5])
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
print("Original:", input_tensor)
print("Real view:", output_tensor)
reconstructed = torch.view_as_complex(output_tensor)
assert torch.equal(reconstructed, input_tensor)
assert output_tensor.shape == (3, 2)
assert output_tensor.stride() == (2, 1)
assert output_tensor.dtype == torch.float32
print("Roundtrip ok")
