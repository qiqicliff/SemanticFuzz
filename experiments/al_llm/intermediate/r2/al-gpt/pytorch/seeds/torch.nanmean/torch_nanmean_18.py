import torch
def main():
    tensor = torch.tensor([
        [1.0, float("nan"), 9.0],
        [float("nan"), 5.0, 7.0],
        [3.0, 4.0, float("nan")],
    ])
    result = torch.nanmean(tensor, dim=-1, keepdim=True)
    expected = torch.tensor([[5.0], [6.0], [3.5]])
    assert torch.allclose(result, expected)
    assert result.shape == (3, 1)
    transposed = tensor.transpose(0, 1)
    reduced = torch.nanmean(transposed, dim=0, keepdim=False, dtype=torch.float64)
    assert reduced.dtype == torch.float64
    assert torch.allclose(reduced, torch.tensor([5.0, 6.0, 3.5], dtype=torch.float64))
    scalar = torch.nanmean(tensor, dim=0, keepdim=False)
    assert scalar.shape == (3,)
    assert torch.allclose(scalar, torch.tensor([2.0, 4.5, 8.0]))
    print(result)
    print(reduced)
    print(scalar)
if __name__ == "__main__":
    main()
