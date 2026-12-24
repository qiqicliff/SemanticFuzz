import torch
input_tensor = torch.tensor([10.0, 21.0, 32.0, 45.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.float32)
out_tensor = torch.empty_like(input_tensor)
returned = torch.div(input_tensor, other_tensor, out=out_tensor)
expected = torch.tensor([5.0, 7.0, 8.0, 9.0], dtype=torch.float32)
torch.testing.assert_close(out_tensor, expected)
torch.testing.assert_close(returned, expected)
assert returned.data_ptr() == out_tensor.data_ptr()
assert out_tensor.shape == input_tensor.shape
assert out_tensor.dtype == torch.float32
assert torch.isfinite(out_tensor).all()
assert out_tensor[0].item() == 5.0
assert out_tensor[1].item() == 7.0
assert out_tensor[2].item() == 8.0
assert out_tensor[3].item() == 9.0
second_input = torch.tensor([1.0, 7.0, 20.0])
second_other = torch.tensor([4.0, 2.0, 8.0])
second_out = torch.zeros(3)
second_returned = torch.div(second_input, second_other, out=second_out)
torch.testing.assert_close(second_returned, torch.tensor([0.25, 3.5, 2.5]))
assert second_returned.data_ptr() == second_out.data_ptr()
assert second_out.shape == (3,)
