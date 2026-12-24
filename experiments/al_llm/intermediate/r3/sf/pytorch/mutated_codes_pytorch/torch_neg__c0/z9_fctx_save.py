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

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
assert output_tensor.shape == input_tensor.shape
assert output_tensor.dtype == input_tensor.dtype
assert torch.all(output_tensor == torch.tensor([-1.0, 2.0, -3.5, 4.2]))
