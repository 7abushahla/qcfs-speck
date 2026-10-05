import math
import torch
import torch.nn as nn
from torchvision.models import resnet18 as _tv_resnet18
from torchvision.models import resnet34 as _tv_resnet34
from .ResNet import *
from .VGG import *
from .layer import *


# ── torchvision-based QCFS ResNet18 ─────────────────────────────────────────

class QCFSResNet(nn.Module):
    """
    Standard torchvision ResNet18 with nn.ReLU replaced by QCFS IF modules.

    Produces bit-for-bit identical computation to QCFS's hand-written
    Models/ResNet.py, verified by forward-pass comparison with shared weights.

    CIFAR adaptations (same as QCFS custom ResNet):
      - conv1: 7×7 stride-2 → 3×3 stride-1
      - maxpool removed (nn.Identity)
      - fc adjusted to num_classes

    Each BasicBlock gets two independent IF modules (if_mid, if_post) —
    matching QCFS's one-IF-per-activation-site design.
    """

    def __init__(self, num_classes: int = 10, L: int = 8, thresh: float = 8.0):
        super().__init__()

        base = _tv_resnet18(weights=None)
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        base.fc = nn.Linear(512, num_classes)

        # --- stem: ReLU → IF -------------------------------------------------
        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = IF(L=L, thresh=thresh)
        self.maxpool = base.maxpool

        # --- residual stages: split shared relu into two IFs per block --------
        for layer in [base.layer1, base.layer2, base.layer3, base.layer4]:
            for block in layer:
                block.if_mid  = IF(L=L, thresh=thresh)
                block.if_post = IF(L=L, thresh=thresh)
                del block.relu

                def _make_forward(blk):
                    def forward(x):
                        identity = x
                        out = blk.conv1(x)
                        out = blk.bn1(out)
                        out = blk.if_mid(out)
                        out = blk.conv2(out)
                        out = blk.bn2(out)
                        if blk.downsample is not None:
                            identity = blk.downsample(x)
                        out += identity
                        out = blk.if_post(out)
                        return out
                    return forward

                block.forward = _make_forward(block)

        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4
        self.avgpool = base.avgpool
        self.fc      = base.fc

        # --- SNN temporal infrastructure (same as custom ResNet) --------------
        self.T = 0
        self.merge  = MergeTemporalDim(0)
        self.expand = ExpandTemporalDim(0)

    def set_T(self, T):
        self.T = T
        for m in self.modules():
            if isinstance(m, (IF, ExpandTemporalDim)):
                m.T = T
            if isinstance(m, IF):
                print(m.thresh)

    def set_L(self, L):
        for m in self.modules():
            if isinstance(m, IF):
                m.L = L

    def forward(self, x):
        if self.T > 0:
            x = add_dimention(x, self.T)
            x = self.merge(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        if self.T > 0:
            x = self.expand(x)
        return x


class QCFSResNet34(nn.Module):
    """
    Standard torchvision ResNet34 with ``nn.ReLU`` replaced by QCFS IF modules.

    Same CIFAR adaptations and BasicBlock monkey-patch pattern as :class:`QCFSResNet`.
    """

    def __init__(self, num_classes: int = 10, L: int = 8, thresh: float = 8.0):
        super().__init__()

        base = _tv_resnet34(weights=None)
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        base.fc = nn.Linear(512, num_classes)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = IF(L=L, thresh=thresh)
        self.maxpool = base.maxpool

        for layer in [base.layer1, base.layer2, base.layer3, base.layer4]:
            for block in layer:
                block.if_mid = IF(L=L, thresh=thresh)
                block.if_post = IF(L=L, thresh=thresh)
                del block.relu

                def _make_forward(blk):
                    def forward(x):
                        identity = x
                        out = blk.conv1(x)
                        out = blk.bn1(out)
                        out = blk.if_mid(out)
                        out = blk.conv2(out)
                        out = blk.bn2(out)
                        if blk.downsample is not None:
                            identity = blk.downsample(x)
                        out += identity
                        out = blk.if_post(out)
                        return out

                    return forward

                block.forward = _make_forward(block)

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.fc = base.fc

        self.T = 0
        self.merge = MergeTemporalDim(0)
        self.expand = ExpandTemporalDim(0)

    def set_T(self, T):
        self.T = T
        for m in self.modules():
            if isinstance(m, (IF, ExpandTemporalDim)):
                m.T = T
            if isinstance(m, IF):
                print(m.thresh)

    def set_L(self, L):
        for m in self.modules():
            if isinstance(m, IF):
                m.L = L

    def forward(self, x):
        if self.T > 0:
            x = add_dimention(x, self.T)
            x = self.merge(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        if self.T > 0:
            x = self.expand(x)
        return x


def init_weights_fixed(model: nn.Module, seed: int = 42) -> nn.Module:
    """
    Re-initialise all Conv2d and Linear weights with a dedicated, isolated
    torch.Generator seeded at `seed`.

    This is equivalent to tf.keras.initializers.HeUniform(seed=42):
      • Kaiming Uniform (a=√5) for Conv2d and Linear weights  — PyTorch default
      • Uniform fan-in bound for biases                        — PyTorch default
      • ones / zeros for BatchNorm weight / bias               — always constant

    **Order:** Conv2d / Linear are initialised in **lexicographic order of**
    ``named_modules()`` **names** (skipping the root ``""``), then BatchNorm2d
    in the same way.  Two models that share the **same** names for those layers
    therefore consume the **same** RNG stream and get **identical**
    conv/linear/bn tensors for the same ``seed`` — suitable for parallel sweeps
    without copying weights between jobs.  This includes:

    * **ResNet18 / ResNet34** — ``QCFSResNet`` / ``QCFSResNet34`` vs Matched
      ``GraphModule`` from the torchvision CIFAR stem (same submodule names).
    * **ResNet-20** — ``Models.ResNet.resnet20`` (``ResNet4Cifar`` + ``IF``) vs
      Matched ``ResNet4CifarReLU`` after ReLU→``QCFSActQ`` and FX split: Conv/BN/Linear
      paths are identical to the IF model, so **independent** ``init_weights_fixed``
      with the same seed matches **bit-for-bit** on those tensors (verified in
      ``verify_qcfs_matched_alignment.py``).

    WHY an isolated generator?
    PyTorch's default ``__init__`` draws from the *global* RNG.  This routine
    overwrites weights from a private generator so prior RNG use does not
    affect the result.

    Call immediately after model construction and before training.
    """
    # PyTorch 2.x: kaiming_uniform_ / uniform_ with generator= require the
    # generator to live on the same device as the tensor (CPU vs CUDA).
    try:
        _dev = next(model.parameters()).device
    except StopIteration:
        _dev = torch.device("cpu")
    gen = torch.Generator(device=_dev)
    gen.manual_seed(seed)

    conv_linear = sorted(
        [(n, m) for n, m in model.named_modules()
         if n and isinstance(m, (nn.Conv2d, nn.Linear))],
        key=lambda t: t[0],
    )
    for _name, m in conv_linear:
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5), generator=gen)
        if m.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(m.bias, -bound, bound, generator=gen)

    bns = sorted(
        [(n, m) for n, m in model.named_modules()
         if n and isinstance(m, nn.BatchNorm2d)],
        key=lambda t: t[0],
    )
    for _name, m in bns:
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

    return model


def model_to_wqat(model: nn.Module, weight_bits: int, symmetric: bool = True) -> nn.Module:
    """
    Convert all Conv2d and Linear layers in a model to their QAT equivalents
    (QATConv2d / QATLinear), which fake-quantize weights with STE during forward.

    Call this BEFORE training (or fine-tuning) to enable weight QAT.
    The FP32 latent weights are preserved; quantization is on-the-fly.

    weight_bits recommendation: match to activation precision via L = 2^b - 1
      L=3  (2-bit activations) → weight_bits=2
      L=15 (4-bit activations) → weight_bits=4
      L=255(8-bit activations) → weight_bits=8
    """
    for name, module in model._modules.items():
        if module is None:
            continue
        if isinstance(module, nn.Conv2d) and not isinstance(module, QATConv2d):
            qat = QATConv2d(
                module.in_channels, module.out_channels, module.kernel_size,
                stride=module.stride, padding=module.padding,
                dilation=module.dilation, groups=module.groups,
                bias=module.bias is not None,
                padding_mode=module.padding_mode,
                weight_bits=weight_bits,
                symmetric=symmetric,
            )
            qat.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                qat.bias.data.copy_(module.bias.data)
            model._modules[name] = qat
        elif isinstance(module, nn.Linear) and not isinstance(module, QATLinear):
            qat = QATLinear(
                module.in_features, module.out_features,
                bias=module.bias is not None,
                weight_bits=weight_bits,
                symmetric=symmetric,
            )
            qat.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                qat.bias.data.copy_(module.bias.data)
            model._modules[name] = qat
        elif module._modules:
            model_to_wqat(module, weight_bits, symmetric)
    return model


def bits_for_L(L: int) -> int:
    """Return minimum bits needed to match activation precision of QCFS level L."""
    return math.ceil(math.log2(L + 1)) if L > 0 else 1


# ── Per-layer mixed-precision activation utilities ─────────────────────────────

def count_IF(model: nn.Module) -> int:
    """Return the number of IF modules in the model (= number of quantized activation sites)."""
    return sum(1 for m in model.modules() if isinstance(m, IF))


def describe_IF_layers(model: nn.Module) -> list:
    """
    Return a list of (index, name, module) for every IF module in iteration order.
    Useful for building an L_list: the i-th entry maps to the i-th IF module.

    Example
    -------
    for i, name, m in describe_IF_layers(model):
        print(f'[{i}] {name}  L={m.L}  thresh={m.thresh.item():.4f}')
    """
    result = []
    idx = 0
    for name, m in model.named_modules():
        if isinstance(m, IF):
            result.append((idx, name, m))
            idx += 1
    return result


def set_L_per_layer(model: nn.Module, L_list: list) -> nn.Module:
    """
    Assign a different L to each IF module in model (mixed-precision activations).

    Parameters
    ----------
    model  : any QCFS model containing IF modules
    L_list : list of int, one entry per IF module in modules() order.
             Use describe_IF_layers(model) or count_IF(model) to know the
             expected length.  Valid values: 3 (2-bit), 15 (4-bit), 255 (8-bit).

    Returns
    -------
    model modified in-place (also returned for convenience).

    Raises
    ------
    ValueError if len(L_list) != count_IF(model).

    Example
    -------
    # ResNet18/CIFAR10 has 17 IF modules:
    # index 0          = conv1
    # index 1,2        = conv2_x block 0 (residual, act)
    # index 3,4        = conv2_x block 1 (residual, act)
    # index 5,6        = conv3_x block 0 (residual, act)
    # ...
    # index 15,16      = conv5_x block 1 (residual, act)
    L_list = [3] * 3 + [15] * 6 + [255] * 8   # low bits early, high bits late
    set_L_per_layer(model, L_list)
    """
    if_modules = [m for m in model.modules() if isinstance(m, IF)]
    n = len(if_modules)
    if len(L_list) != n:
        raise ValueError(
            f"L_list has {len(L_list)} entries but model has {n} IF modules. "
            f"Run describe_IF_layers(model) to inspect them."
        )
    for m, L in zip(if_modules, L_list):
        m.L = L
    return model


def L_list_identifier(L_list: list) -> str:
    """
    Compact run-length encoding of an L list for use in checkpoint filenames.

    Examples
    --------
    [3]*17                → 'Lmix[3x17]'
    [3]*3 + [15]*6 + [255]*8  → 'Lmix[3x3-15x6-255x8]'
    """
    if not L_list:
        return 'Lmix[]'
    groups = []
    cur, cnt = L_list[0], 1
    for v in L_list[1:]:
        if v == cur:
            cnt += 1
        else:
            groups.append(f'{cur}x{cnt}')
            cur, cnt = v, 1
    groups.append(f'{cur}x{cnt}')
    return 'Lmix[' + '-'.join(groups) + ']'


def modelpool(MODELNAME, DATANAME, arch='tv'):
    """
    Build a QCFS model.

    arch='tv'     → standard torchvision ResNet with ReLU→IF (recommended)
    arch='custom' → original hand-written QCFS ResNet from Models/ResNet.py
    """
    if 'imagenet' in DATANAME.lower():
        num_classes = 1000
    elif '100' in DATANAME.lower():
        num_classes = 100
    else:
        num_classes = 10

    name = MODELNAME.lower()

    if name == 'resnet18' and arch == 'tv':
        return QCFSResNet(num_classes=num_classes)

    # legacy / custom architectures
    if name == 'vgg16':
        return vgg16(num_classes=num_classes)
    elif name == 'vgg16_wobn':
        return vgg16_wobn(num_classes=num_classes)
    elif name == 'resnet18':
        return resnet18(num_classes=num_classes)
    elif name == 'resnet34':
        return resnet34(num_classes=num_classes)
    elif name == 'resnet20':
        return resnet20(num_classes=num_classes)
    else:
        print("still not support this model")
        exit(0)