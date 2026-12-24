import torch
import torch.ao.quantization

observer = torch.ao.quantization.observer.MovingAverageMinMaxObserver(averaging_constant=0.1)
input_tensor = torch.randn(2, 4, 8, 8)
observer(input_tensor)
state_dict = torch.ao.quantization.observer.get_observer_state_dict(observer)

assert isinstance(state_dict, dict)
assert len(state_dict) > 0
assert any(k in state_dict for k in ("min_val", "max_val", "ch_min_val", "ch_max_val"))

print("State dict entries:")
for key in state_dict:
    print(key, state_dict[key].numel())
