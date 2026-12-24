import torch

def test_int_not_with_out():
    input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
    output = torch.empty_like(input_tensor)
    result = torch.bitwise_not(input_tensor, out=output)
    expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
    assert result is output
    assert torch.equal(output, expected)
    assert torch.equal(result, expected)
    print("Input: ", input_tensor)
    print("Output:", output)
    print("Test int_not_with_out passed")

if __name__ == "__main__":
    test_int_not_with_out()
