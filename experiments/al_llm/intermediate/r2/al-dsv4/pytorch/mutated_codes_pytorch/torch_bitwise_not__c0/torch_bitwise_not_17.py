import torch

def test_bitwise_not_bool():
    input_tensor = torch.tensor([True, False, True, False])
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([False, True, False, True])
    assert torch.equal(result, expected)
    print("Input:", input_tensor)
    print("Result:", result)
    print("Expected:", expected)
    print("Dtype:", result.dtype)
    print("Shape:", result.shape)
    print("Numel:", result.numel())
    print("Logical NOT works as expected")

test_bitwise_not_bool()
