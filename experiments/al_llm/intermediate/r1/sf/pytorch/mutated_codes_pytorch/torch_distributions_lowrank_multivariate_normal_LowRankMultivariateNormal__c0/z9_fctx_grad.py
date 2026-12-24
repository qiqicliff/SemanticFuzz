import torch as _fctx_T
def _fctx_mk(_fn):
    def _wrap(*_a, **_k):
        _t = _fn(*_a, **_k)
        try:
            if _fctx_T.is_tensor(_t) and _t.is_floating_point():
                return _t.clone().detach().requires_grad_(True)
        except Exception:
            pass
        return _t
    return _wrap
for _nm in ('tensor', 'randn', 'rand', 'zeros', 'ones', 'full', 'arange'):
    _f = getattr(_fctx_T, _nm, None)
    if _f is not None:
        try:
            setattr(_fctx_T, _nm, _fctx_mk(_f))
        except Exception:
            pass

    import torch
    from torch.distributions import LowRankMultivariateNormal

    loc = torch.tensor([1.0, 2.0, 3.0])
    cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
    cov_diag = torch.tensor([0.8, 0.9, 1.0])

    dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)

    sample = dist.sample()
    assert sample.shape == loc.shape
    assert sample.dtype == loc.dtype

    log_prob = dist.log_prob(sample)
    assert log_prob.shape == torch.Size()
    assert not torch.isnan(log_prob).any()
    assert not torch.isinf(log_prob).any()

    mean = dist.mean
    assert mean.shape == loc.shape
    assert torch.allclose(mean, loc, atol=1e-6)

    cov = dist.covariance_matrix
    assert cov.shape == torch.Size([3, 3])
    assert not torch.isnan(cov).any()
    assert not torch.isinf(cov).any()

    prec = dist.precision_matrix
    assert prec.shape == torch.Size([3, 3])
    assert not torch.isnan(prec).any()
    assert not torch.isinf(prec).any()
_fctx_out = None
for _nm, _v in list(globals().items()):
    if _nm.startswith('_fctx'):
        continue
    try:
        if _fctx_T.is_tensor(_v) and _v.requires_grad and _v.grad_fn is not None:
            _fctx_out = _v
            break
    except Exception:
        pass
if _fctx_out is not None:
    try:
        _fctx_T.autograd.backward(_fctx_out)
    except Exception:
        pass
