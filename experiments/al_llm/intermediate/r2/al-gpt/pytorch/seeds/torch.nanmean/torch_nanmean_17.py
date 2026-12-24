import torch
def main():
    values = torch.tensor([[float("nan"), 2.0, 6.0], [8.0, float("nan"), 4.0]])
    output = torch.empty(2, dtype=torch.float64)
    returned = torch.nanmean(values, dim=1, keepdim=False, dtype=torch.float64, out=output)
    assert returned.data_ptr() == output.data_ptr()
    expected = torch.tensor([4.0, 6.0], dtype=torch.float64)
    assert torch.allclose(output, expected)
    assert output.dtype == torch.float64
    row_keep = torch.empty((2, 1), dtype=torch.float32)
    torch.nanmean(values, dim=1, keepdim=True, dtype=torch.float32, out=row_keep)
    assert row_keep.shape == (2, 1)
    assert torch.allclose(row_keep, torch.tensor([[4.0], [6.0]]))
    column_output = torch.empty(3, dtype=torch.float32)
    torch.nanmean(values, dim=0, out=column_output)
    assert torch.allclose(column_output, torch.tensor([8.0, 2.0, 5.0]))
    print(output)
    print(row_keep)
    print(column_output)
if __name__ == "__main__":
    main()
