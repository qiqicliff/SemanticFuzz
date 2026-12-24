import torch as _fctx_T
def _fctx_main():
    import torch

    input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
    output_tensor = torch.view_as_real(input_tensor)

    assert output_tensor.shape == (3, 4, 2)
    assert output_tensor.dtype == torch.float32
    assert output_tensor.requires_grad == input_tensor.requires_grad
    assert torch.equal(output_tensor[..., 0], input_tensor.real)
    assert torch.equal(output_tensor[..., 1], input_tensor.imag)

_fctx_main = _fctx_T.compile(_fctx_main)
_fctx_main()
