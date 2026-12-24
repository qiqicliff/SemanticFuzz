import torch

def test_bitwise_not_int():
    input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
    assert torch.equal(result, expected)
    print("Input:", input_tensor)
    print("Result:", result)
    print("Expected:", expected)
    print("Dtype:", result.dtype)
    print("Shape:", result.shape)
    print("Device:", result.device)
    print("Test passed")

test_bitwise_not_int()
