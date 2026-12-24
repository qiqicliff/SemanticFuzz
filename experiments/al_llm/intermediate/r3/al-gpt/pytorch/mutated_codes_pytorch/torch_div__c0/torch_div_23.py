import torch
def main():
    real_part = torch.tensor([4.0, 0.0, -3.0], dtype=torch.float32)
    imag_part = torch.tensor([2.0, 1.0, 3.0], dtype=torch.float32)
    complex_input = torch.complex(real_part, imag_part)
    complex_other = torch.tensor([2.0, 1.0, -1.0], dtype=torch.complex64)
    result = torch.div(complex_input, complex_other)
    expected = torch.tensor([2 + 0j, 1j, 3 - 3j], dtype=torch.complex64)
    torch.testing.assert_close(result, expected)
    assert result.dtype == torch.complex64
    mixed_other = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)
    mixed_result = torch.div(complex_input, mixed_other)
    assert mixed_result.dtype == torch.complex128
    mixed_expected = torch.tensor([2 + 1j, 0 + 0.5j, -1.5 + 1.5j], dtype=torch.complex128)
    torch.testing.assert_close(mixed_result, mixed_expected)
    numerator = torch.tensor([1, 2, 3], dtype=torch.int16)
    denominator = torch.tensor([2, 2, 2], dtype=torch.int16)
    promoted = torch.div(numerator, denominator)
    assert promoted.dtype == torch.float32
    torch.testing.assert_close(promoted, torch.tensor([0.5, 1.0, 1.5]))
    print(result)
    print(mixed_result)
if __name__ == "__main__":
    main()
