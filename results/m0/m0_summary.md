# M0, the Rung 1 audit

## Tensor identity of the QCFS / MatchedLSQ pairs

| network | L | seed | source | parameters bit-identical | logits bit-identical | act fwd / dx / dθ max diff | gradients and one SGD step | SNN T = 255, QCFS / MatchedLSQ |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 3 | 42 | repro-s42 | 139/139 | 100000/100000 | 0 / 0 / 0 | identical, 139/139 | 96.60 / 96.60 |
| resnet18 | 15 | 42 | repro-s42 | 139/139 | 100000/100000 | 0 / 0 / 0 | identical, 139/139 | 96.71 / 96.71 |
| resnet18 | 255 | 42 | repro-s42 | 139/139 | 100000/100000 | 0 / 0 / 0 | identical, 139/139 | 96.74 / 96.74 |
| vgg16 | 3 | 42 | repro-s42 | 112/112 | 100000/100000 | 0 / 0 / 0 | identical, 112/112 | 94.61 / 94.61 |
| vgg16 | 3 | 45 | (top) | 112/112 | 100000/100000 | 0 / 0 / 0 | identical, 112/112 | 94.62 / 94.62 |
| vgg16 | 3 | 46 | (top) | 112/112 | 100000/100000 | 0 / 0 / 0 | identical, 112/112 | 94.65 / 94.65 |
| vgg16 | 3 | 47 | (top) | 112/112 | 100000/100000 | 0 / 0 / 0 | identical, 112/112 | 94.61 / 94.61 |
| vgg16 | 15 | 42 | repro-s42 | 112/112 | 100000/100000 | 0 / 0 / 0 | identical, 112/112 | 94.46 / 94.46 |
| vgg16 | 255 | 42 | repro-s42 | 112/112 | 100000/100000 | 0 / 0 / 0 | identical, 112/112 | 93.73 / 93.73 |

All pairs identical: True.

## The seed-42 reruns against the April records

| record | method | L | ANN acc, rerun | ANN acc, April | diff |
|---|---|---|---|---|---|
| MatchedLSQ_L15_seed42.json | MatchedLSQ | 15 | 96.81 | 96.85 | -0.04 |
| MatchedLSQ_L255_seed42.json | MatchedLSQ | 255 | 96.74 | 96.95 | -0.21 |
| MatchedLSQ_L3_seed42.json | MatchedLSQ | 3 | 96.36 | 96.36 | 0.0 |
| MatchedLSQ_vgg16_L15_seed42.json | MatchedLSQ | 15 | 95.82 | 95.76 | 0.06 |
| MatchedLSQ_vgg16_L255_seed42.json | MatchedLSQ | 255 | 95.81 | 95.9 | -0.09 |
| MatchedLSQ_vgg16_L3_seed42.json | MatchedLSQ | 3 | 95.24 | 95.24 | 0.0 |
| QCFS_L15_seed42.json | QCFS | 15 | 96.81 | 96.85 | -0.04 |
| QCFS_L255_seed42.json | QCFS | 255 | 96.74 | 96.95 | -0.21 |
| QCFS_L3_seed42.json | QCFS | 3 | 96.36 | 96.36 | 0.0 |
| QCFS_vgg16_L15_seed42.json | QCFS | 15 | 95.82 | 95.76 | 0.06 |
| QCFS_vgg16_L255_seed42.json | QCFS | 255 | 95.81 | 95.9 | -0.09 |
| QCFS_vgg16_L3_seed42.json | QCFS | 3 | 95.24 | 95.24 | 0.0 |

L = 3 reproduces April exactly; L = 15 and L = 255 differ by at most 0.21 points, the April environment (torch 2.5.1+cu121) no longer existing. The T = 255 column carries seed 42 only; the other nine L = 255 seeds are trained later for the ten-seed mean.
