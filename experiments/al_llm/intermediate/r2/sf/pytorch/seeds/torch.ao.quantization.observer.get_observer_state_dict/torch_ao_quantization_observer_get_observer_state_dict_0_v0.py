import torch
import torch.ao.quantization

observer = torch.ao.quantization.observer.PerChannelMinMaxObserver()
observer(torch.randn(5, 3, 4, 4))
state_dict = torch.ao.quantization.observer.get_observer_state_dict(observer)
assert isinstance(state_dict, dict)
assert len(state_dict) > 0
assert "min_val" in state_dict or "max_val" in state_dict or "ch_min_val" in state_dict or "ch_max_val" in state_dict