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

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)

assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.device == input_tensor.device
assert result.layout == input_tensor.layout
assert not result.requires_grad
