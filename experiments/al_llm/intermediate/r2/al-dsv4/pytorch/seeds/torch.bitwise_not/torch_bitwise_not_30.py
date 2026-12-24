import torch

def test_bitwise_not():
    tensors = [
        torch.tensor([0, 1, 2, 3], dtype=torch.uint8),
        torch.tensor([True, False], dtype=torch.bool),
        torch.tensor([5, -6], dtype=torch.int64),
    ]
    for t in tensors:
        r = torch.bitwise_not(t)
        print("Input:", t)
        print("Output:", r)
        assert r.dtype == t.dtype
        print("Passed")

test_bitwise_not()
