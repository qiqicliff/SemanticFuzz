import torch as _fctx_T
import torch

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()

torch.autograd.grad_mode.set_multithreading_enabled(True)
z.backward()
grad1 = x.grad.clone()

torch.autograd.grad_mode.set_multithreading_enabled(False)
x.grad.zero_()
z.backward()
grad2 = x.grad.clone()

assert grad1.shape == grad2.shape
assert grad1.dtype == grad2.dtype
assert torch.allclose(grad1, grad2, atol=1e-6)
for _nm, _v in list(globals().items()):
    if _nm.startswith('_fctx'):
        continue
    try:
        if _fctx_T.is_tensor(_v) and _v.numel() > 0:
            _t = _v.float().clone()
            _t1 = _fctx_T.sin(_t)
            _t2 = _fctx_T.tanh(_t1)
            _t3 = _fctx_T.clamp(_t2, -1, 1)
            _t4 = _fctx_T.exp(_t3)
            _t5 = _fctx_T.sigmoid(_t4)
            break
    except Exception:
        pass
