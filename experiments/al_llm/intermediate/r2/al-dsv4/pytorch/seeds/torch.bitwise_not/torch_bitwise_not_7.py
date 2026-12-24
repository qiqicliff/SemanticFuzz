import torch

def test_2d_bool_not_with_out():
    input_tensor = torch.tensor([[True, False], [False, True]])
    output = torch.empty_like(input_tensor)
    result = torch.bitwise_not(input_tensor, out=output)
    expected = torch.tensor([[False, True], [True, False]])
    assert result is output
    assert torch.equal(output, expected)
    assert result.dtype == torch.bool
    print("Input:\n", input_tensor)
    print("Output:\n", output)
    print("Test 2d_bool_not_with_out passed")

if __name__ == "__main__":
    test_2d_bool_not_with_out()
