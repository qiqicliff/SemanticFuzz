import torch
import torch.ao.quantization

observer = torch.ao.quantization.observer.MinMaxObserver()
observer(torch.tensor([-2.0, 0.5, 3.0]))
state_dict = torch.ao.quantization.observer.get_observer_state_dict(observer)
assert isinstance(state_dict, dict)
assert len(state_dict) > 0
assert "min_val" in state_dict
assert torch.equal(state_dict["min_val"], torch.tensor(-2.0))
assert torch.equal(state_dict["max_val"], torch.tensor(3.0))
assert observer.min_val.item() == -2.0
assert observer.max_val.item() == 3.0
assert all(isinstance(key, str) for key in state_dict)
assert all(torch.is_tensor(value) for value in state_dict.values())
