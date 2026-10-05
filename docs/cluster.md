# Running on the SLURM cluster

The same AWS SLURM cluster as [PCD-YOLO](https://github.com/7abushahla/PCD-YOLO) (private) and the thesis sweeps. Its storage and limits were surveyed for PCD-YOLO on 28 July 2026 (`scripts/verify_login.sh` and `scripts/verify_gpu.sh` there); the numbers below come from that survey.

## Layout

| Thing | Where |
|---|---|
| Repository | anywhere on `/shared`; everything lives inside it |
| CIFAR-10 | `<repo>/data/cifar10` (gitignored), fetched by `scripts/cluster/stage-data.sh` |
| Results | `QCFS/sweep-results/`, `MatchedLSQ/sweep-results/` (JSON committed, `.pth` not) |
| SLURM logs | `logs/slurm/<job-name>-<jobid>.out` (gitignored) |
| Conda | `/opt/miniconda/etc/profile.d/conda.sh`, env `qcfs-speck` |
| SLURM | `--account=acc-mialhajri --partition=gpu --gres=gpu:1` |
| Caps per job | `--cpus-per-task=4`, `--mem=8G` |
| GPU | NVIDIA A10G, 24 GB, driver 570.86.15 (CUDA 12.8) |

## First-time setup (login node, which has network)

```bash
git clone git@github.com:7abushahla/qcfs-speck.git /shared/$USER/qcfs-speck
cd /shared/$USER/qcfs-speck
bash scripts/cluster/setup-env.sh       # conda env, cu128 torch 2.10.0, import check, unit tests
bash scripts/cluster/stage-data.sh      # CIFAR-10 (reuses the thesis copy on /shared), md5 and split sizes checked
sbatch scripts/cluster/verify_gpu.sh    # 15 minutes; then read logs/slurm/qs-verify-<jobid>.out
```

`setup-env.sh` asserts that torch is a CUDA 12.8 build. Default PyPI wheels are CUDA 13 builds; they install cleanly and then abort on a compute node with "driver is too old". If `$HOME` has under 10 GB free it stops and tells you to point conda's `envs_dirs` and `pkgs_dirs` at `/shared`.

The thesis env at `/shared/b00090279/shared/b00090279/myenv` also works (same torch 2.10.0); pass `--env /shared/b00090279/shared/b00090279/myenv` to `make_sweep.py` to use it.

## Sweeps

Launchers are generated, never hand-written, so the arms of a sweep cannot drift apart in a flag. Always generate, inspect, then submit from the repository root.

```bash
# every arm on its own GPU: 2 methods x 3 L x 3 seeds = 18 jobs
python scripts/make_sweep.py --methods QCFS,MatchedLSQ --archs vgg16 \
    --Ls 3,15,255 --seeds 42,43,44 --name vgg16-paired
bash sweeps/vgg16-paired/submit_all.sh

# fewer, longer jobs: three seeds back to back per job (walltime covers all three)
python scripts/make_sweep.py ... --group-size 3 --time 72:00:00

# flags the training scripts gain in later milestones pass through unchanged
python scripts/make_sweep.py ... --extra "--pixel-bits 4"

squeue -u $USER
tail -f logs/slurm/<job-name>-<jobid>.out
```

Defaults are those of every thesis result: 300 epochs, batch 300, SGD with learning rate 0.1 and weight decay 5e-4, cosine schedule, `--det` with zero DataLoader workers (which fixes the augmentation order). A VGG-16 run takes about four hours on an A10G.

Jobs are resumable at the arm level. `sweep_seeds.py` skips a seed whose result JSON exists, so resubmitting a job after a walltime kill or a crash reruns only the unfinished arms. A failing arm does not abort the arms after it; the job prints a summary and exits nonzero.

Each job checks, before any training, that it runs from the repository root, that CIFAR-10 is staged, and that a real cuDNN convolution runs on the allocated GPU. An environment that is subtly wrong for a node imports fine and fails hours into a run; the convolution catches it in seconds.

`--dev` is passed as `$CUDA_VISIBLE_DEVICES`, so the GPU SLURM assigned is the one used. Do not set `CUDA_VISIBLE_DEVICES` in a job script.

## Storage

| Path | Type | Read | Use |
|---|---|---|---|
| `/shared` | NFS | about 100 MB/s | repository, data and results at rest |
| `/scratch` | node-local NVMe | about 2.4 GB/s | `TMPDIR` of every job |
| `/home` | NFS | | nearly full; keep conda envs and data out |
| `/tmp` | root EBS volume | 11.7 MB/s | avoid; jobs redirect `TMPDIR` to `/scratch` |

CIFAR-10 needs no staging to `/scratch`. torchvision reads the six pickled batches (about 180 MB) into memory once per run, so `/shared` is read once at startup and never during an epoch.

## Aggregation

```bash
python scripts/aggregate_sweep.py --arch vgg16              # mean and std over seeds per method and L
python scripts/aggregate_sweep.py --results-tag <tag>       # a tagged sweep
```
