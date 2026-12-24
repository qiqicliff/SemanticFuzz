import torch

def test_bitwise_not_out():
    input_tensor = torch.tensor([[1, -2], [3, 0]], dtype=torch.int64)
    out = torch.empty_like(input_tensor)
    result = torch.bitwise_not(input_tensor, out=out)
    expected = torch.tensor([[-2, 1], [-4, -1]], dtype=torch.int64)
    assert result is out
    assert torch.equal(out, expected)
    print("Input:\n", input_tensor)
    print("Output:\n", out)
    print("Expected:\n", expected)
    print("Result is out:", result is out)
    print("Dtype:", out.dtype)

test_bitwise_not_out()
