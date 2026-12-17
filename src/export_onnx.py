"""Export the final ResNet18 to ONNX for serverless deployment (Vercel) and verify it matches PyTorch.

The ONNX graph returns everything the web app needs from ONE forward pass:
  logits, layer4 feature map (for Grad-CAM), pooled layer2/3/4 features (for the out-of-distribution guard).
Grad-CAM needs no autograd here: the head is GlobalAvgPool -> (Dropout) -> Linear, so for the predicted class c
the gradient of the logit w.r.t. each layer4 activation is w_c[k] / (H*W); Grad-CAM = ReLU(sum_k w_c[k] * A_k),
i.e. exactly the CAM, identical after min-max normalisation.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, Path(__file__).parent.as_posix())
from ood import load_model

ROOT = Path(__file__).resolve().parents[1]


class Wrapper(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):                       # x: standardised (N,3,64,64)
        m = self.m
        h = m.maxpool(m.relu(m.bn1(m.conv1(x)))); h = m.layer1(h)
        h2 = m.layer2(h); h3 = m.layer3(h2); h4 = m.layer4(h3)
        g4 = h4.mean((2, 3))
        return m.fc(g4), h4, h2.mean((2, 3)), h3.mean((2, 3)), g4


if __name__ == "__main__":
    m = load_model(); w = Wrapper(m).eval()
    out = ROOT / "vercel_app" / "model" / "resnet18_tl.onnx"; out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, 64, 64)
    torch.onnx.export(w, x, str(out), input_names=["x"], output_names=["logits", "a4", "g2", "g3", "g4"], opset_version=17, dynamo=False)
    print("exported", out, round(out.stat().st_size / 1e6, 1), "MB")
    import onnxruntime as ort
    s = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    xs = torch.randn(8, 3, 64, 64); worst = 0
    for i in range(8):
        a = s.run(None, {"x": xs[i:i + 1].numpy()})
        with torch.no_grad(): b = w(xs[i:i + 1])
        worst = max(worst, max(float(np.abs(p - q.numpy()).max()) for p, q in zip(a, b)))
    print("max abs difference vs PyTorch over outputs:", worst)
