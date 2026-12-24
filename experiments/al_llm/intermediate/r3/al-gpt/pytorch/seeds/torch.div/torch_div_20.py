import torch
def main():
    input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
    other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
    result = torch.div(input_tensor, other_tensor)
    expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
    torch.testing.assert_close(result, expected)
    assert result.dtype == torch.float32
    int_tensor = torch.tensor([3, 5, 7], dtype=torch.int32)
    float_tensor = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)
    promoted = torch.div(int_tensor, float_tensor)
    assert promoted.dtype == torch.float64
    torch.testing.assert_close(promoted, torch.tensor([1.5, 2.5, 3.5], dtype=torch.float64))
    scalar_result = torch.div(input_tensor, torch.tensor(2.0))
    torch.testing.assert_close(scalar_result, torch.tensor([2.0, 3.0, 4.0]))
    assert torch.all(torch.isfinite(result))
    print(result)
    print(promoted)
if __name__ == "__main__":
    main()
