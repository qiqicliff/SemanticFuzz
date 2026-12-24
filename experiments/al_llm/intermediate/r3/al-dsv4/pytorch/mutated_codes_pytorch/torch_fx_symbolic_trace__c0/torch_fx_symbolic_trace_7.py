import torch
import torch.fx

def aggregate(data, flag):
    if flag:
        return data.sum()
    return data.mean()

data = torch.arange(6, dtype=torch.float32)
concrete_args = {"flag": False}
gm = torch.fx.symbolic_trace(aggregate, concrete_args=concrete_args)
print(gm.code)
result = gm(data)
expected = data.mean()
assert torch.equal(result, expected)
print("done")
print(result)
