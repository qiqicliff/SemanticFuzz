import torch
def choose_first(*args, **kwargs):
    return {"value": args[0], "label": kwargs.get("label")}
wrapped = torch.overrides.wrap_torch_function(choose_first, "choose_first")
item = torch.tensor(6, dtype=torch.int64)
output = wrapped(item, torch.tensor(8), label="kept")
assert callable(wrapped)
assert isinstance(output, dict)
assert output["value"] is item
assert output["label"] == "kept"
plain = wrapped(42, label="scalar")
assert plain["value"] == 42
assert plain["label"] == "scalar"
assert item.dtype == torch.int64
print(output["value"].item())
