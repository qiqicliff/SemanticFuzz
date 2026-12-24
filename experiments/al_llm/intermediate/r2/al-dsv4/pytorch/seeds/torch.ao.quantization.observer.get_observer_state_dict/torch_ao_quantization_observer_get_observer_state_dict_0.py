import torch
import torch.ao.quantization

observer = torch.ao.quantization.observer.PerChannelMinMaxObserver()
input_tensor = torch.randn(5, 3, 4, 4)
observer(input_tensor)
state_dict = torch.ao.quantization.observer.get_observer_state_dict(observer)

assert isinstance(state_dict, dict)
assert len(state_dict) > 0
assert any(k in state_dict for k in ("min_val", "max_val", "ch_min_val", "ch_max_val"))

print("Observer stats:")
for key, value in state_dict.items():
    print(key, tuple(value.shape))
