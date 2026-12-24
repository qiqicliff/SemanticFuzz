import torch
import math

log_weights = torch.tensor([-100.0, -200.0, -300.0, -400.0])
log_evidence = torch.tensor([-101.0, -198.0, -301.0, -399.0])
merged = torch.logaddexp(log_weights, log_evidence)
assert torch.isfinite(merged).all()
assert merged.shape == log_weights.shape
assert torch.all(merged >= torch.maximum(log_weights, log_evidence))
assert torch.all(merged <= torch.maximum(log_weights, log_evidence) + math.log(2))
shift = torch.tensor(150.0)
stable = torch.logaddexp(log_weights + shift, log_evidence + shift) - shift
assert torch.allclose(stable, merged, atol=1e-5)
assert torch.allclose(merged, torch.logaddexp(log_evidence, log_weights))
assert (merged > log_weights).all()
assert (merged > log_evidence).all()
prob = torch.exp(merged)
assert torch.isfinite(prob).all()
assert (prob > 0).all()
print(merged)
