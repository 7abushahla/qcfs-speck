"""
Matched-LSQ: QCFS-equivalent QAT for ResNet18 CIFAR-10

Proves that QCFS is standard activation QAT by applying the same quantization
function (QCFSActQ) as a fake-quant module after nn.ReLU on an unmodified
torchvision ResNet18.

    torchvision ResNet18  +  ReLU → Sequential(ReLU, QCFSActQ)

No architecture modifications. No custom ResNet. Just standard QAT insertion.

Training is identical to QCFS for fair comparison:
  SGD lr=0.1, momentum=0.9, wd=5e-4, CosineAnnealingLR, 300 epochs, batch=300, seed=42
  Same CIFAR-10 augmentation (AutoAugment + Cutout via QCFS Preprocess)

Usage:
  python train.py --num-bits 2 --dev 0
  python train.py --num-bits 4 --dev 0
  python train.py --num-bits 8 --dev 0

Checkpoints: cifar10-checkpoints/resnet18_MatchedA{b}.pth
"""

import argparse
import copy
import logging
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# ── Paths ──────────────────────────────────────────────────────────────────────
THESIS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(THESIS_ROOT / "QCFS"))
sys.path.insert(0, str(THESIS_ROOT / "common"))

from sweep_cifar10 import default_cifar10_root

from matched_resnet_builder import build_matched_resnet18, split_shared_quantizers

from qcfs_act_q import QCFSActQ

# Architecture-independent deterministic initializer (shared with QCFS training)
from Models import init_weights_fixed

# QCFS augmentation for training parity
try:
    from Preprocess.augment import CIFAR10Policy, Cutout
    _HAS_QCFS_AUG = True
except ImportError:
    _HAS_QCFS_AUG = False

DATA_DIR = default_cifar10_root()


# ── Reproducibility ────────────────────────────────────────────────────────────
def seed_all(seed: int, det: bool = False):
    """Seed all RNGs.  Matches QCFS/utils.seed_all (PYTHONHASHSEED + CUDA seeds)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if det:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# ── Logger ─────────────────────────────────────────────────────────────────────
def get_logger(log_path: str) -> logging.Logger:
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s")
        fh = logging.FileHandler(log_path)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


# ── Model ──────────────────────────────────────────────────────────────────────
# Implementation lives in matched_resnet_builder.py (torchvision resnet18 + QAT).
# Thesis/common/qcfs_equiv_resnet18.build_resnet18_cifar(mode="matched", L=…) uses the same.


def build_matched_model(num_bits: int, num_classes: int = 10,
                        init_thresh: float = 8.0) -> nn.Module:
    """
    QCFS-Equivalent LSQ model (Matched-LSQ) — maximum equivalence to QCFS:
        - FP32 weights, torchvision ResNet18 (see matched_resnet_builder)
        - QCFSActQ activations + per-call-site split (split_shared_quantizers)

    Checkpoint naming: resnet18_MatchedA{num_bits}.pth
    """
    return build_matched_resnet18(num_bits, num_classes, init_thresh)


def matched_to_snn(model: nn.Module) -> nn.Module:
    """
    Legacy: convert Matched (QCFSActQ) to SNN in place on the Matched graph.

    **Sweeps and equivalence checks** use ``Thesis/common/qcfs_snn_pipeline.py`` instead:
    stage weights into ``QCFSResNet`` then ``replace_IF_with_spikingjelly`` so QCFS
    and Matched share one conversion and ``eval_snn_sj`` path.

    Conversion: QCFSActQ → ScaledNeuronSJ(scale=λ)
    Conv2d / Linear (FP32) are kept as-is.

    The result uses ScaledNeuronSJ (soft reset, 0.5·thresh warmup at t=0).
    Evaluate with eval_snn_sj(…, init_v_frac=0.0) — warmup is internal.
    """
    from sj_compat import ScaledNeuronSJ   # QCFS dir is already on sys.path

    model = copy.deepcopy(model).eval()

    def _convert(module: nn.Module):
        for name, child in module.named_children():
            if isinstance(child, QCFSActQ):
                scale = child.upper_bound
                setattr(module, name, ScaledNeuronSJ(scale=scale))
            elif (isinstance(child, nn.Sequential)
                    and len(child) == 2
                    and isinstance(child[0], nn.ReLU)
                    and isinstance(child[1], QCFSActQ)):
                scale = child[1].upper_bound
                setattr(module, name, ScaledNeuronSJ(scale=scale))
            else:
                _convert(child)

    _convert(model)
    _fix_shared_snn_neurons(model)
    return model


def _fix_shared_snn_neurons(model: nn.Module) -> None:
    """
    Fix torchvision BasicBlock's shared-relu problem for SNN mode.

    After matched_to_snn, if a block's self.relu is a *shared* ScaledNeuronSJ that
    is called twice in forward(), both sites hit the same stateful neuron.  On the
    second call, the internal time-step is already advanced, corrupting the membrane
    state and producing near-random accuracy (~10%).

    Three cases are handled:

    Case A — fx-split (split_shared_quantizers produced relu + relu_site1):
        matched_to_snn converts both to independent ScaledNeuronSJ and the recompiled
        fx graph already routes each call site to its own neuron.  Nothing to do.

    Case B — legacy heuristic split (_split_shared_acts_for_training_resnet
        produced act1 / act2):
        matched_to_snn converts both to ScaledNeuronSJ and the monkey-patched forward
        already routes each site correctly.  Nothing to do.

    Case C — unpatched shared relu (act-only / W+A models not passed through any
        split utility, e.g. models built without build_matched_model):
        Detected by relu being a ScaledNeuronSJ with no relu_site1 / act1 / act2
        siblings.  Fix: deepcopy into act1/act2, monkey-patch forward.
    """
    from sj_compat import ScaledNeuronSJ   # already on sys.path

    for module in model.modules():
        # Case A: fx-based split — relu and relu_site1 are independent ScaledNeuronSJ;
        # the recompiled GraphModule forward already routes them correctly.
        if (hasattr(module, 'relu_site1')
                and isinstance(getattr(module, 'relu', None), ScaledNeuronSJ)
                and isinstance(module.relu_site1, ScaledNeuronSJ)):
            continue

        # Case B: legacy act1/act2 split — forward already patched.
        if (hasattr(module, 'act1') and isinstance(module.act1, ScaledNeuronSJ)
                and hasattr(module, 'act2') and isinstance(module.act2, ScaledNeuronSJ)):
            continue

        # Case C: unpatched shared relu → needs splitting.
        if not (hasattr(module, 'relu') and isinstance(module.relu, ScaledNeuronSJ)
                and hasattr(module, 'conv1') and hasattr(module, 'bn1')
                and hasattr(module, 'conv2') and hasattr(module, 'bn2')):
            continue

        act1 = module.relu                    # original (first call site)
        act2 = copy.deepcopy(module.relu)     # independent copy (second call site)
        module.act1 = act1
        module.act2 = act2
        del module.relu

        def _patched_forward(self, x):
            identity = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.act1(out)
            out = self.conv2(out)
            out = self.bn2(out)
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            out = self.act2(out)
            return out

        module.forward = types.MethodType(_patched_forward, module)


# ── Data ───────────────────────────────────────────────────────────────────────
def get_cifar10(batch_size: int, workers: int, generator: torch.Generator = None):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    if _HAS_QCFS_AUG:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            CIFAR10Policy(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            Cutout(n_holes=1, length=16),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)
    # workers=0 must be requested explicitly (via --det or --workers 0) for
    # fully deterministic augmentation.  The isolated generator handles batch
    # order regardless of the worker count.
    nw = workers
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=nw, pin_memory=torch.cuda.is_available(),
                              generator=generator)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=nw, pin_memory=torch.cuda.is_available())
    return train_loader, test_loader


# ── Train / Val ────────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct    += out.argmax(1).eq(y).sum().item()
        total      += y.size(0)
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def val_epoch(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += model(x).argmax(1).eq(y).sum().item()
        total   += y.size(0)
    return 100.0 * correct / total


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Matched-LSQ: QCFS-equivalent QAT')
    parser.add_argument('--num-bits',     type=int,   default=4,
                        help='Bit width for activation quantization (2 / 4 / 8)')
    parser.add_argument('--epochs',       type=int,   default=300)
    parser.add_argument('--batch-size',   type=int,   default=300)
    parser.add_argument('--lr',           type=float, default=0.1)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--workers',      type=int,   default=4,
                        help='DataLoader worker processes (default 4). '
                             'Overridden to 0 when --det is set.')
    parser.add_argument('--det',          action='store_true', default=False,
                        help='Deterministic mode: cudnn.deterministic=True, '
                             'cudnn.benchmark=False, num_workers=0. '
                             'Use for QCFS vs Matched-LSQ comparison runs. '
                             'Slower (~20-40%%) but eliminates all controllable '
                             'stochasticity. Isolated generator and Python/numpy '
                             'reseeding are always active regardless of this flag.')
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--dev',          type=str,   default='0')
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.dev
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed, det=args.det)

    ckpt_dir = Path("cifar10-checkpoints")
    ckpt_dir.mkdir(exist_ok=True)

    identifier = f"resnet18_MatchedA{args.num_bits}"

    logger = get_logger(str(ckpt_dir / f"{identifier}.log"))
    aug_str = "QCFS AutoAugment+Cutout" if _HAS_QCFS_AUG else "basic"
    logger.info(f"CIFAR-10 root: {DATA_DIR}")
    logger.info(f"Matched-LSQ A{args.num_bits} (QCFS-equiv) | SGD lr={args.lr} | {args.epochs} epochs | aug={aug_str}")

    # ── Build model first, THEN create the DataLoader ─────────────────────────
    # An isolated generator drives the DataLoader sampler so batch order is
    # independent of how much RNG the model construction consumes.
    # num_workers=0 (enforced inside get_cifar10 when generator is given) keeps
    # augmentation in the main process, giving identical per-sample transforms
    # for any model architecture with the same seed.
    model = build_matched_model(args.num_bits).to(device)
    init_weights_fixed(model, seed=args.seed)   # architecture-independent init

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Re-seed Python/numpy so augmentation starts from the same state regardless
    # of how much RNG model construction consumed.  The torch DataLoader sampler
    # uses its own isolated generator (dl_gen) and is therefore already clean.
    # Both of these are always active — they have no speed cost.
    random.seed(args.seed)
    np.random.seed(args.seed)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)
    # --det forces num_workers=0 for fully deterministic augmentation ordering
    effective_workers = 0 if args.det else args.workers
    train_loader, test_loader = get_cifar10(args.batch_size, effective_workers,
                                            generator=dl_gen)

    best_acc = 0.0
    for epoch in range(args.epochs):
        loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        logger.info(f"Epoch:[{epoch}/{args.epochs}]\t loss={loss:.5f}\t acc={train_acc:.3f}")
        scheduler.step()

        test_acc = val_epoch(model, test_loader, device)
        logger.info(f"Epoch:[{epoch}/{args.epochs}]\t Test acc={test_acc:.3f}\n")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), ckpt_dir / f"{identifier}.pth")

    logger.info(f"Best Test acc={best_acc:.3f}")


if __name__ == "__main__":
    main()
