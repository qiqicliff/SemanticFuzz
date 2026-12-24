import torch

def test_uint8_not():
    input_tensor = torch.tensor([0, 1, 2, 255], dtype=torch.uint8)
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([255, 254, 253, 0], dtype=torch.uint8)
    assert torch.equal(result, expected)
    assert result.dtype == torch.uint8
    assert result.shape == input_tensor.shape
    assert result.numel() == 4
    print("Input: ", input_tensor)
    print("Output:", result)
    print("Test uint8_not passed")

if __name__ == "__main__":
    test_uint8_not()
