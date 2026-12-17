"""Compare training-step speed: CPU vs DirectML GPU (run with the .venv-dml interpreter)."""
import sys, time
import torch
sys.path.insert(0, __import__("pathlib").Path(__file__).parent.as_posix())
from models import EuroCNN, resnet18_transfer

def bench(dev, mk, n=15, bs=128):
    m = mk().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    x = torch.randn(bs, 3, 64, 64).to(dev); y = torch.randint(0, 10, (bs,)).to(dev)
    for i in range(n + 3):
        if i == 3: t = time.time()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        loss.item()
    return (time.time() - t) / n

import torch_directml
dml = torch_directml.device()
for name, mk in (("EuroCNN", lambda: EuroCNN()), ("ResNet18", lambda: resnet18_transfer(pretrained=False))):
    print(name, "cpu  s/step: %.3f" % bench("cpu", mk))
    try:
        print(name, "dml  s/step: %.3f" % bench(dml, mk))
    except Exception as e:
        print(name, "dml failed:", repr(e)[:200])
