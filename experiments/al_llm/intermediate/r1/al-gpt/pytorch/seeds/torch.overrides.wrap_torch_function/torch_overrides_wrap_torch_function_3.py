import torch
def dummy_func(*args, **kwargs):
    return {"args": args, "kwargs": kwargs}
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
result = wrapped_func(1, "x", flag=True)
assert callable(wrapped_func)
assert isinstance(result, dict)
assert result["args"] == (1, "x")
assert result["kwargs"] == {"flag": True}
assert wrapped_func.__name__ == "dummy_func"
assert len(result["args"]) == 2
assert "flag" in result["kwargs"]
second = wrapped_func(torch.tensor([3.0]), tag="tensor")
assert isinstance(second["args"][0], torch.Tensor)
assert second["kwargs"]["tag"] == "tensor"
