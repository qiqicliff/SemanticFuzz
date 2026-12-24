import torch
import torch.fx
def select_operation(x, mode):
    if mode == "square":
        return x * x
    return x + 2
gm = torch.fx.symbolic_trace(
    select_operation,
    concrete_args={"mode": "square"},
)
input_data = torch.randn(5)
output = gm(input_data, "square")
expected = input_data * input_data
torch.testing.assert_close(output, expected)
print(output)
print(gm.graph)
