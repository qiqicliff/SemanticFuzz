import torch

def main():
    input_data = torch.tensor([[1.0, 2.0, float("nan")], [4.0, 8.0, 10.0]])
    result = torch.nanmean(input_data, dim=0, keepdim=True, dtype=torch.float64)
    expected = torch.tensor([[2.5, 5.0, 10.0]], dtype=torch.float64)
    assert result.dtype == torch.float64
    assert result.shape == torch.Size([1, 3])
    assert torch.allclose(result, expected, equal_nan=True)
    print(result)
    print(result.shape)

if __name__ == "__main__":
    main()
    print("keepdim and dtype behavior passed")
    sample = torch.tensor([[float("nan"), 3.0]])
    print(torch.nanmean(sample, dim=1, keepdim=True))
    print("done")
