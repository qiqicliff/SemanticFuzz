import torch

def test_bool_not():
    input_tensor = torch.tensor([True, False, True, False])
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([False, True, False, True])
    assert torch.equal(result, expected)
    assert result.dtype == torch.bool
    assert result.shape == input_tensor.shape
    assert result.numel() == 4
    print("Input: ", input_tensor)
    print("Output:", result)
    print("Test bool_not passed")

if __name__ == "__main__":
    test_bool_not()
