import torch
values = torch.tensor([True, False, True, False, False, True], dtype=torch.bool)
original = values.clone()
view = values[::2]
expected = torch.tensor([False, False, True], dtype=torch.bool)
result = torch.bitwise_not(view)
assert torch.equal(result, expected)
assert result.shape == view.shape
assert torch.equal(values, original)
out = torch.empty_like(view)
returned = torch.bitwise_not(view, out=out)
assert torch.equal(out, expected)
assert returned.data_ptr() == out.data_ptr()
all_true = torch.ones((4,), dtype=torch.bool)
all_false = torch.bitwise_not(all_true)
assert not torch.any(all_false).item()
assert all_false.tolist() == [False, False, False, False]
