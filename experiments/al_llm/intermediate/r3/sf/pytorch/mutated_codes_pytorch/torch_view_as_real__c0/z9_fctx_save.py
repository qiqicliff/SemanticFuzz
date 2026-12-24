import torch as _fctx_T
import io as _fctx_io
_fctx_buf = _fctx_io.BytesIO()
try:
    _fctx_T.save(_fctx_T.tensor([1.0, 2.0]), _fctx_buf)
    _fctx_buf.seek(0)
    _fctx_T.load(_fctx_buf)
except Exception:
    pass
import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)

assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.requires_grad == input_tensor.requires_grad
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
