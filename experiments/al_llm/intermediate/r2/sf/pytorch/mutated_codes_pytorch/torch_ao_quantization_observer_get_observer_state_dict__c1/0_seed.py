import torch
import torch.ao.quantization

class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 5, 3, padding=1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))

model = SimpleModel()
model.qconfig = torch.ao.quantization.get_default_qconfig('fbgemm')
torch.ao.quantization.prepare_qat(model, inplace=True)

x = torch.randn(2, 3, 8, 8)
model(x)
state_dict = torch.ao.quantization.observer.get_observer_state_dict(model)
assert isinstance(state_dict, dict)
assert len(state_dict) > 0
assert any(k.endswith('_min') or k.endswith('_max') for k in state_dict.keys())