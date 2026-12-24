import torch as _fctx_T

def _fctx_main():
    import torch
    import torch.optim as optim

    params = [torch.tensor(1.0, requires_grad=True)]
    optimizer = optim.SGD(params, lr=0.1)
    lr_lambda = lambda epoch: 0.95 ** epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

    initial_lr = optimizer.param_groups[0]["lr"]
    scheduler.step()
    new_lr = optimizer.param_groups[0]["lr"]
    assert new_lr == initial_lr * 0.95

    for _ in range(3):
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == initial_lr * (0.95 ** 4)

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
