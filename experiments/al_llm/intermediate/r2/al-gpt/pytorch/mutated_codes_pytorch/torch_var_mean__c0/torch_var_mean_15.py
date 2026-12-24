import torch
input_data = torch.tensor([[2.0, 4.0],
                           [6.0, 8.0],
                           [10.0, 12.0]])
variance_out = torch.empty(2)
mean_out = torch.empty(2)
var, mean = torch.var_mean(
    input_data,
    dim=0,
    correction=0,
    keepdim=False,
    out=(variance_out, mean_out)
)
expected_var = input_data.var(dim=0, correction=0)
expected_mean = input_data.mean(dim=0)
assert var is variance_out
assert mean is mean_out
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
print(var)
print(mean)
print("variance reused:", var.data_ptr() == variance_out.data_ptr())
