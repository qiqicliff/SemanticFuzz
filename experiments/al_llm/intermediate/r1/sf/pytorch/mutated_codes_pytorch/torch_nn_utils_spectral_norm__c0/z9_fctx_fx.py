import torch as _fctx_T

def _fctx_main():
    import torch
    import torch.nn as nn

    input_tensor = torch.randn(3, 4, 5, 6)
    module = nn.Conv2d(4, 8, 3)
    module.weight.data.copy_(input_tensor[:, :8, :, :])

    torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')

    original_weight = module.weight.data.clone()
    output = module(torch.randn(1, 4, 5, 6))

    assert module.weight.shape == original_weight.shape
    assert module.weight.dtype == original_weight.dtype
    assert not torch.equal(module.weight.data, original_weight)
    assert output.shape == (1, 8, 3, 4)

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
