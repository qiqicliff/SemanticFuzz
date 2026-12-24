import torch

def test_bitwise_not_uint8():
    input_tensor = torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8)
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([255, 254, 128, 127, 0], dtype=torch.uint8)
    assert torch.equal(result, expected)
    print("Input:", input_tensor)
    print("Result:", result)
    print("Expected:", expected)
    print("Dtype:", result.dtype)
    print("Min:", result.min())
    print("Max:", result.max())
    print("Uint8 bitwise NOT test passed")

test_bitwise_not_uint8()
