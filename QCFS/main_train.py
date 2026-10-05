import argparse
import os
import torch
import warnings
import torch.nn as nn
import torch.nn.parallel
import torch.optim
from Models import modelpool, model_to_wqat, bits_for_L, init_weights_fixed, \
                    set_L_per_layer, count_IF, describe_IF_layers, L_list_identifier, \
                    QCFSResNet
from Preprocess import datapool
from utils import train, val, seed_all, get_logger

parser = argparse.ArgumentParser(description='PyTorch Training')
# just use default setting
parser.add_argument('-j','--workers', default=4, type=int, metavar='N',
                    help='DataLoader worker processes (default 4). '
                         'Overridden to 0 when --det is set.')
parser.add_argument('--det', action='store_true', default=False,
                    help='Deterministic mode: cudnn.deterministic=True, '
                         'cudnn.benchmark=False, num_workers=0. '
                         'Use for QCFS vs Matched-LSQ comparison runs. '
                         'Slower (~20-40%%) but eliminates all controllable '
                         'stochasticity. Isolated generator and Python/numpy '
                         'reseeding are always active regardless of this flag.')
parser.add_argument('-b','--batch_size', default=300, type=int,metavar='N',help='mini-batch size')
parser.add_argument('--seed', default=42, type=int, help='seed for initializing training. ')
parser.add_argument('-suffix','--suffix', default='', type=str,help='suffix')
parser.add_argument('-T', '--time', default=0, type=int, help='snn simulation time')

# model configuration
parser.add_argument('-data', '--dataset',default='cifar100',type=str,help='dataset')
parser.add_argument('-arch','--model',default='vgg16',type=str,help='model')
parser.add_argument('--tv', action='store_true', default=True,
                    help='Use standard torchvision ResNet with ReLU→IF (default). '
                         'Produces identical computation to the custom QCFS ResNet '
                         'but shares the same base implementation as Matched-LSQ.')
parser.add_argument('--custom-arch', dest='tv', action='store_false',
                    help='Use the original hand-written QCFS ResNet from Models/ResNet.py. '
                         'For backward compatibility with old checkpoints only.')

# training configuration
parser.add_argument('--epochs',default=300,type=int,metavar='N',help='number of total epochs to run')
parser.add_argument('-lr','--lr',default=0.1,type=float,metavar='LR', help='initial learning rate') # 0.05 for cifar100 / 0.1 for cifar10
parser.add_argument('-wd','--weight_decay',default=5e-4, type=float, help='weight_decay')
parser.add_argument('-dev','--device',default='0',type=str,help='device')
parser.add_argument('-L', '--L', default=8, type=int,
                    help='Uniform activation quantization level for all layers '
                         '(e.g. 3=2-bit, 15=4-bit, 255=8-bit). '
                         'Ignored when --L-list is given.')
parser.add_argument('--L-list', default='', type=str,
                    help='Per-layer activation L values as a comma-separated list '
                         '(one per IF module, in forward order). Enables mixed-precision '
                         'activation quantization. Overrides -L. '
                         'ResNet18/CIFAR10 has 17 IF modules:\n'
                         '  0         → conv1\n'
                         '  1,2       → conv2_x block0 (residual, act)\n'
                         '  3,4       → conv2_x block1 (residual, act)\n'
                         '  5,6       → conv3_x block0 (residual, act)\n'
                         '  7,8       → conv3_x block1 (residual, act)\n'
                         '  9,10      → conv4_x block0 (residual, act)\n'
                         '  11,12     → conv4_x block1 (residual, act)\n'
                         '  13,14     → conv5_x block0 (residual, act)\n'
                         '  15,16     → conv5_x block1 (residual, act)\n'
                         'Example: --L-list 3,3,3,3,3,15,15,15,15,255,255,255,255,255,255,255,255')
parser.add_argument('--count-IF', action='store_true', default=False,
                    help='Print the number of IF modules in the model and their names, then exit. '
                         'Use this to build a valid --L-list.')
parser.add_argument('-wb', '--weight_bits', default=0, type=int,
                    help='Weight QAT bits (0 = FP32, no weight quantization). '
                         'Use -wb=-1 to auto-match activation bits: ceil(log2(L+1)).')
parser.add_argument('--asym-weights', action='store_true', default=False,
                    help='Use asymmetric weight quantization (with zero-point z). '
                         'Default is symmetric (z=0), which is standard for weights.')
parser.add_argument('--resume', default='', type=str,
                    help='Path to a .pth checkpoint to load model weights from before training. '
                         'Only weights are restored — optimizer and LR schedule start fresh. '
                         'Use for PASCAL Phase B: load the Phase A warmup checkpoint, '
                         'then pass --L-list to switch to mixed-precision and fine-tune.')

args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    global args
    import random, numpy as np
    seed_all(args.seed, det=args.det)

    # ── Deterministic data pipeline ───────────────────────────────────────────
    # An isolated generator drives the DataLoader sampler so that batch order
    # is independent of how much RNG the model construction consumes.
    # num_workers=0 (enforced inside GetCifar10 when generator is given) keeps
    # augmentation in the main process, giving identical per-sample transforms
    # for any model architecture with the same seed.
    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)

    # preparing model first so its RNG consumption doesn't affect data order
    arch = 'tv' if args.tv else 'custom'
    model = modelpool(args.model, args.dataset, arch=arch)
    init_weights_fixed(model, seed=args.seed)   # architecture-independent init

    # Re-seed Python/numpy so augmentation (CIFAR10Policy, Cutout) starts from
    # the same state regardless of what model construction consumed.
    # Matches the equivalent block in LSQ/train.py for full symmetry.
    import random as _random
    _random.seed(args.seed)
    np.random.seed(args.seed)

    # ── Activation quantization level (uniform or per-layer) ──────────────────
    L_list = None
    if args.L_list:
        try:
            L_list = [int(x.strip()) for x in args.L_list.split(',')]
        except ValueError:
            raise SystemExit(f'--L-list must be comma-separated integers, got: {args.L_list!r}')

    if args.count_IF:
        n = count_IF(model)
        print(f'\nModel "{args.model}" / dataset "{args.dataset}" has {n} IF modules:\n')
        for idx, name, m in describe_IF_layers(model):
            print(f'  [{idx:>2}]  {name}')
        print(f'\nSupply exactly {n} values to --L-list.')
        raise SystemExit(0)

    if L_list is not None:
        n = count_IF(model)
        if len(L_list) != n:
            raise SystemExit(
                f'--L-list has {len(L_list)} values but model has {n} IF modules. '
                f'Run with --count-IF to inspect them.'
            )
        set_L_per_layer(model, L_list)
        l_tag = L_list_identifier(L_list)   # e.g. 'Lmix[3x3-15x6-255x8]'
    else:
        model.set_L(args.L)
        l_tag = f'L[{args.L}]'

    # optional weight QAT: replace Conv2d/Linear with QAT versions
    wb = args.weight_bits
    if wb == -1:
        # auto-match: use the dominant (most common) L value
        dominant_L = (max(set(L_list), key=L_list.count) if L_list else args.L)
        wb = bits_for_L(dominant_L)
    if wb > 0:
        model_to_wqat(model, wb, symmetric=not args.asym_weights)

    log_dir = '%s-checkpoints'% (args.dataset)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    model.to(device)

    if args.resume:
        from pathlib import Path as _Path
        _ckpt = _Path(args.resume)
        if not _ckpt.exists():
            raise SystemExit(f'--resume: checkpoint not found: {_ckpt}')
        model.load_state_dict(torch.load(_ckpt, map_location='cpu'))
        print(f'Loaded weights from {_ckpt}  (optimizer and scheduler start fresh)')

    criterion = nn.CrossEntropyLoss().to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_acc = 0

    identifier = args.model
    identifier += f'_{l_tag}'
    if wb > 0:
        identifier += '_W[%d]'%(wb)

    if not args.suffix == '':
        identifier += '_%s'%(args.suffix)

    logger = get_logger(os.path.join(log_dir, '%s.log'%(identifier)))
    if L_list is not None:
        logger.info(f'start training! mixed-precision L={L_list}, weight_bits={wb if wb > 0 else "FP32"}')
    else:
        logger.info(f'start training! L={args.L}, weight_bits={wb if wb > 0 else "FP32"}')

    # Re-seed Python/numpy so augmentation (RandomCrop/Flip/AutoAugment/Cutout)
    # starts from a known state that is identical regardless of model architecture.
    # Always active — no speed cost.
    random.seed(args.seed)
    np.random.seed(args.seed)

    # --det forces num_workers=0 for fully deterministic augmentation ordering
    effective_workers = 0 if args.det else args.workers

    # preparing data — AFTER model construction so dl_gen is uncontaminated
    train_loader, test_loader = datapool(args.dataset, args.batch_size,
                                         workers=effective_workers, generator=dl_gen)

    for epoch in range(args.epochs):
        loss, acc = train(model, device, train_loader, criterion, optimizer, args.time)
        logger.info('Epoch:[{}/{}]\t loss={:.5f}\t acc={:.3f}'.format(epoch , args.epochs, loss, acc))
        scheduler.step()
        tmp = val(model, test_loader, device, args.time)
        logger.info('Epoch:[{}/{}]\t Test acc={:.3f}\n'.format(epoch , args.epochs, tmp))

        if best_acc < tmp:
            best_acc = tmp
            torch.save(model.state_dict(), os.path.join(log_dir, '%s.pth'%(identifier)))

    logger.info('Best Test acc={:.3f}'.format(best_acc))

if __name__ == "__main__":
    main()
