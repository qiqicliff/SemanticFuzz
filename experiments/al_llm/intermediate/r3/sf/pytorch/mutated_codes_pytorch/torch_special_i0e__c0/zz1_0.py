import torch
input_data = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807, 9223372036854775807, 9223372036854775807, 
    9223372036854775807])
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert not torch.isnan(result).any()
assert (result >= 0).all()
