import torch
def main():
    input_data = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, float("nan")]])
    result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
    expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
    assert torch.allclose(result, expected)
    assert result.dtype == torch.float32
    column_result = torch.nanmean(input_data, dim=0, keepdim=True)
    column_expected = torch.tensor([[2.5, 5.0, 3.0]])
    assert torch.allclose(column_result, column_expected)
    assert column_result.shape == (1, 3)
    full_result = torch.nanmean(input_data)
    assert torch.isclose(full_result, torch.tensor(3.25))
    print(result)
    print(column_result)
    print(full_result)
    return result
if __name__ == "__main__":
    main()
