import torch

def main():
    input_data = torch.tensor([[1.0, float("nan")], [3.0, 5.0]])
    output = torch.empty(2, dtype=torch.float32)
    returned = torch.nanmean(input_data, dim=1, keepdim=False, out=output)
    expected = torch.tensor([1.0, 4.0], dtype=torch.float32)
    assert returned.data_ptr() == output.data_ptr()
    assert torch.allclose(output, expected, equal_nan=True)
    assert returned.shape == torch.Size([2])
    print(output)
    print(returned)

if __name__ == "__main__":
    main()
    print("out parameter behavior passed")
    target = torch.empty(1, dtype=torch.float32)
    torch.nanmean(torch.tensor([[float("nan")]]), dim=1, out=target)
    assert torch.isnan(target[0])
    print("done")
