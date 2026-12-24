import torch
import torch.ao.quantization

observer = torch.ao.quantization.observer.PerChannelMinMaxObserver(ch_axis=1)
observer(torch.tensor([[[1.0, 2.0], [4.0, 8.0]], [[-3.0, 5.0], [0.0, 6.0]]]))
state_dict = torch.ao.quantization.observer.get_observer_state_dict(observer)
assert isinstance(state_dict, dict)
assert len(state_dict) > 0
assert "min_val" in state_dict
assert "max_val" in state_dict
assert torch.equal(state_dict["min_val"], torch.tensor([-3.0, 0.0]))
assert torch.equal(state_dict["max_val"], torch.tensor([5.0, 8.0]))
assert observer.min_val.numel() == 2
assert observer.max_val.numel() == 2
assert all(torch.is_tensor(value) for value in state_dict.values())
