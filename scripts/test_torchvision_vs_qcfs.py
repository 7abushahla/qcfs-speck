"""
Verify: torchvision ResNet18 + IF swap == QCFS custom ResNet18.

Build both models, copy weights from one to the other via a name mapping,
feed the same input, check outputs are bit-identical.
"""
import sys, torch, torch.nn as nn
from collections import OrderedDict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "QCFS"))
from torchvision.models import resnet18 as tv_resnet18
from Models.layer import IF, MergeTemporalDim, ExpandTemporalDim, add_dimention
from Models import modelpool

torch.manual_seed(0)

# ── 1. Build QCFS custom ResNet18 ────────────────────────────────────────────
qcfs = modelpool("resnet18", "cifar10")
qcfs.set_L(15)
qcfs.eval()

# ── 2. Build torchvision ResNet18 + swap ReLU → IF ───────────────────────────
tv = tv_resnet18(weights=None)
tv.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
tv.maxpool = nn.Identity()
tv.fc      = nn.Linear(tv.fc.in_features, 10)

def replace_relu_with_if(model, L=15, thresh=8.0):
    """Replace every nn.ReLU in the model with an independent IF module."""
    # Stem: model.relu → IF
    model.relu = IF(L=L, thresh=thresh)

    # Each BasicBlock: one self.relu called twice → two independent IFs
    for name, block in model.named_modules():
        if block.__class__.__name__ == "BasicBlock":
            block.relu  = IF(L=L, thresh=thresh)   # mid-residual activation
            block.relu2 = IF(L=L, thresh=thresh)   # post-add activation

            # Patch forward to use relu2 for the second activation
            import types
            def make_forward(blk):
                def forward(self, x):
                    identity = x
                    out = self.conv1(x)
                    out = self.bn1(out)
                    out = self.relu(out)
                    out = self.conv2(out)
                    out = self.bn2(out)
                    if self.downsample is not None:
                        identity = self.downsample(x)
                    out += identity
                    out = self.relu2(out)
                    return out
                return types.MethodType(forward, blk)
            block.forward = make_forward(block)

replace_relu_with_if(tv, L=15, thresh=8.0)
tv.eval()

# ── 3. Map weights: QCFS → torchvision ───────────────────────────────────────
# Build explicit name mapping
name_map = OrderedDict()

# Stem
name_map["conv1.0"] = "conv1"          # Conv2d
name_map["conv1.1"] = "bn1"            # BN
name_map["conv1.2"] = "relu"           # IF

# Blocks
qcfs_stages = ["conv2_x", "conv3_x", "conv4_x", "conv5_x"]
tv_stages   = ["layer1",  "layer2",  "layer3",  "layer4"]

for qs, ts in zip(qcfs_stages, tv_stages):
    for block_idx in range(2):
        qb = f"{qs}.{block_idx}"
        tb = f"{ts}.{block_idx}"
        # residual_function: Conv-BN-IF-Conv-BN
        name_map[f"{qb}.residual_function.0"] = f"{tb}.conv1"   # Conv2d
        name_map[f"{qb}.residual_function.1"] = f"{tb}.bn1"     # BN
        name_map[f"{qb}.residual_function.2"] = f"{tb}.relu"    # IF (mid)
        name_map[f"{qb}.residual_function.3"] = f"{tb}.conv2"   # Conv2d
        name_map[f"{qb}.residual_function.4"] = f"{tb}.bn2"     # BN
        # post-add activation
        name_map[f"{qb}.act"] = f"{tb}.relu2"                   # IF (post-add)
        # shortcut (downsample) — only exists for stride!=1 blocks
        name_map[f"{qb}.shortcut.0"] = f"{tb}.downsample.0"     # Conv2d
        name_map[f"{qb}.shortcut.1"] = f"{tb}.downsample.1"     # BN

# FC
name_map["fc"] = "fc"

# Copy parameters
qcfs_sd = qcfs.state_dict()
tv_sd   = tv.state_dict()

copied, skipped = 0, 0
for qname, param in qcfs_sd.items():
    # Find matching tv name by checking prefixes in name_map
    matched = False
    for q_prefix, t_prefix in name_map.items():
        if qname.startswith(q_prefix + "."):
            suffix = qname[len(q_prefix):]
            tv_name = t_prefix + suffix
            if tv_name in tv_sd:
                tv_sd[tv_name] = param.clone()
                copied += 1
                matched = True
            break
    if not matched:
        skipped += 1

tv.load_state_dict(tv_sd, strict=False)
print(f"Copied {copied} parameters, skipped {skipped} (merge/expand/T-related)")

# ── 4. Compare outputs ───────────────────────────────────────────────────────
x = torch.randn(2, 3, 32, 32)

with torch.no_grad():
    out_qcfs = qcfs(x)
    out_tv   = tv(x)

print(f"\nQCFS output shape:       {out_qcfs.shape}")
print(f"Torchvision output shape: {out_tv.shape}")
print(f"Max absolute difference:  {(out_qcfs - out_tv).abs().max().item():.2e}")
print(f"Bit-for-bit identical:    {torch.equal(out_qcfs, out_tv)}")

# Also check a larger batch
x2 = torch.randn(16, 3, 32, 32)
with torch.no_grad():
    out_qcfs2 = qcfs(x2)
    out_tv2   = tv(x2)
print(f"\nLarger batch (16):")
print(f"Max absolute difference:  {(out_qcfs2 - out_tv2).abs().max().item():.2e}")
print(f"Bit-for-bit identical:    {torch.equal(out_qcfs2, out_tv2)}")

# ── 5. Count IF modules in both ──────────────────────────────────────────────
n_if_qcfs = sum(1 for m in qcfs.modules() if isinstance(m, IF))
n_if_tv   = sum(1 for m in tv.modules()   if isinstance(m, IF))
print(f"\nIF modules — QCFS: {n_if_qcfs}, torchvision: {n_if_tv}")
