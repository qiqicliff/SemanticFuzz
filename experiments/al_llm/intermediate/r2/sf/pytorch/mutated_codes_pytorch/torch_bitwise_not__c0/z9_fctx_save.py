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

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert torch.all(result != input_tensor)

out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(result, out_tensor)
