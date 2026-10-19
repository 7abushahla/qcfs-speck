"""Tests for scripts/make_sweep.py. Standard library only, so they run on the login node and on a laptop.

    python tests/test_make_sweep.py        # or: python -m pytest tests/ -q
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_sweep import Arm, expand_arms, pack_jobs, render_job, write_sweep  # noqa: E402


def test_expand_arms_order_and_count():
    arms = expand_arms(methods=["QCFS", "QCFSActQ"], archs=["vgg16"], Ls=[3, 15, 255], seeds=[42, 43, 44])
    assert len(arms) == 18
    # seeds innermost: a job cut short by the walltime leaves whole (method, arch, L) cells
    assert [a.seed for a in arms[:3]] == [42, 43, 44]
    assert arms[0] == Arm("QCFS", "vgg16", 3, 42)
    assert arms[-1] == Arm("QCFSActQ", "vgg16", 255, 44)


def test_expand_arms_rejects_unknown_method():
    try:
        expand_arms(methods=["LSQ"], archs=["vgg16"], Ls=[3], seeds=[42])
    except ValueError as e:
        assert "LSQ" in str(e)
    else:
        raise AssertionError("unknown method accepted")


def test_pack_jobs():
    arms = expand_arms(methods=["QCFS"], archs=["vgg16"], Ls=[3, 15, 255], seeds=[42, 43, 44])
    assert [len(j) for j in pack_jobs(arms, 1)] == [1] * 9
    assert [len(j) for j in pack_jobs(arms, 3)] == [3, 3, 3]
    assert [len(j) for j in pack_jobs(arms, 4)] == [4, 4, 1]


def test_render_job_contents():
    arms = [Arm("QCFSActQ", "vgg16", 15, 43)]
    text = render_job(arms, job_name="qs-test", time="24:00:00", mem="8G", cpus=4, env="qcfs-speck",
                      epochs=300, batch_size=300, lr=0.1, wd=5e-4, workers=0, det=True,
                      results_tag="nice", extra="--pixel-bits 4")
    for needle in [
        "#SBATCH --account=acc-mialhajri",
        "#SBATCH --partition=gpu",
        "#SBATCH --gres=gpu:1",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=8G",
        "#SBATCH --time=24:00:00",
        "#SBATCH --job-name=qs-test",
        "#SBATCH --output=logs/slurm/%x-%j.out",
        "export CUBLAS_WORKSPACE_CONFIG=:4096:8",
        'export CIFAR10_ROOT="$REPO_ROOT/data/cifar10"',
        "QCFSActQ/sweep_seeds.py",
        "--arch=vgg16",
        "--seeds=43",
        "--L=15",
        "--epochs=300",
        "--batch-size=300",
        "--workers=0",
        "--det",
        "--results-tag=nice",
        "--pixel-bits 4",
        '--dev="${CUDA_VISIBLE_DEVICES:-0}"',
    ]:
        assert needle in text, needle
    # the job refuses to run anywhere but the repository root
    assert "QCFS/sweep_seeds.py" in text and "[FATAL] not at the repo root" in text


def test_render_job_without_det_or_tag():
    text = render_job([Arm("QCFS", "resnet18", 3, 42)], job_name="x", time="1:00:00", mem="8G", cpus=4,
                      env="qcfs-speck", epochs=1, batch_size=300, lr=0.1, wd=5e-4, workers=4, det=False,
                      results_tag=None, extra="")
    assert " --det" not in text and "--results-tag" not in text


def test_write_sweep_files_parse_and_are_deterministic():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        argv = ["--methods", "QCFS,QCFSActQ", "--archs", "vgg16", "--Ls", "3,15", "--seeds", "42,43",
                "--group-size", "2", "--name", "smoke"]
        paths1 = write_sweep(argv + ["--out", d1])
        paths2 = write_sweep(argv + ["--out", d2])
        assert len(paths1) == 4
        for p1, p2 in zip(paths1, paths2):
            assert p1.name == p2.name and p1.read_text() == p2.read_text()
            subprocess.run(["bash", "-n", str(p1)], check=True)
        submit = Path(d1) / "submit_all.sh"
        subprocess.run(["bash", "-n", str(submit)], check=True)
        body = submit.read_text()
        assert all(p.name in body for p in paths1)


def test_results_tag_validated():
    with tempfile.TemporaryDirectory() as d:
        try:
            write_sweep(["--methods", "QCFS", "--archs", "vgg16", "--Ls", "3", "--seeds", "42",
                         "--results-tag", "bad tag", "--out", d])
        except SystemExit:
            pass
        else:
            raise AssertionError("invalid results tag accepted")


def test_float_stage_k_list():
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "float", "--methods", "QCFS", "--archs", "vgg9fc_speck", "--seeds", "42",
                             "--Ks", "3,4,5,0", "--group-size", "4", "--anchor-dir", "results/ksweep", "--out", d])
        text = paths[0].read_text()
        for k in (3, 4, 5, 0):
            assert f"vgg9fc_speck_if_L15_k{k}_s42_float_bnref_relu.pth" in text, k
            assert f"--k={k} " in text, k
        assert text.count("--stage=float") == 4


def test_qat_default_anchor_dir_is_the_bias_head_folder():
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "qat", "--methods", "QCFS", "--archs", "vgg9fc_speck", "--Ls", "2",
                             "--seeds", "42", "--out", d])
        text = paths[0].read_text()
        assert 'INIT="results/anchors300-bias-head/vgg9fc_speck_if_L15_k4_s42_float_bnref_relu.pth"' in text


def test_qat_default_lr_is_0_003():
    # one rule for the matrix (2026-10-13 rate check at L = 2 with the fixed switch): 0.01 collapses VGG-16 from some
    # switch states, 0.003 trains it (test 91.37 at 20 epochs vs 90.14 at 0.001) and VGG-9 is indifferent to the rate
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "qat", "--methods", "QCFS", "--archs", "vgg16_speck", "--Ls", "2",
                             "--seeds", "42", "--out", d])
        assert "--lr=0.003 " in paths[0].read_text()
        import torch
        from train_speck import parse
        ck = str(Path(d) / "anchor.pth")
        torch.save({"state_dict": {}, "record": {"args": {"norm": "bn", "act": "relu"}}}, ck)
        assert parse(["--arch", "vgg16_speck", "--L", "2", "--stage", "qat", "--init-from", ck]).lr == 0.003


def test_qat_default_epochs_is_100():
    # the pilot (2026-10-13): at L = 2 the 100-epoch arm beat 50 and 20 (91.91 / 91.10 / 90.14 test on VGG-16); the
    # joint stage fine-tunes the 300-epoch anchor for a third of its schedule
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "qat", "--methods", "QCFS", "--archs", "vgg16_speck", "--Ls", "2",
                             "--seeds", "42", "--out", d])
        assert "--epochs=100 " in paths[0].read_text()


def test_float_stage_act_qcfs_names_the_qcfs_anchor():
    # --act qcfs on the float stage: the from-scratch QCFS reference, trained at --anchor-L with the activation
    # quantized from epoch one; the file name carries no _relu suffix, and the job passes --snn-T
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "float", "--methods", "QCFS", "--archs", "vgg16_speck", "--seeds", "42",
                             "--k", "5", "--anchor-L", "2", "--act", "qcfs", "--snn-T", "2", "--out", d,
                             "--name", "t"])
        text = paths[0].read_text()
        assert "--act=qcfs" in text and "--snn-T=2" in text and "--L=2" in text
        assert "_L2_k5_s42_float_bnref.pth" in text and "_relu" not in text


def test_float_stage_act_qcfs_trains_one_anchor_per_L():
    # stage 1 of the recipe: the QCFS anchor is trained at the L it serves, so --Ls gives one arm per L
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "float", "--methods", "QCFS", "--archs", "vgg16_speck", "--seeds", "42",
                             "--k", "5", "--Ls", "2,4", "--act", "qcfs", "--out", d, "--name", "t"])
        texts = [p.read_text() for p in paths]
        assert len(texts) == 2
        assert "--L=2 " in texts[0] and "vgg16_speck_if_L2_k5_s42_float_bnref.pth" in texts[0]
        assert "--L=4 " in texts[1] and "vgg16_speck_if_L4_k5_s42_float_bnref.pth" in texts[1]
        assert not any("_relu" in t for t in texts)


def test_qat_stage_starts_from_the_qcfs_anchor_of_the_same_L():
    # stage 2 of the recipe: the joint QAT fine-tune from the QCFS anchor trained at that L
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "qat", "--methods", "QCFS", "--archs", "vgg16_speck", "--Ls", "4",
                             "--seeds", "42", "--k", "5", "--act", "qcfs", "--anchor-dir", "results/qcfs-scratch",
                             "--out-dir", "results/s2", "--out", d, "--name", "t"])
        text = paths[0].read_text()
        assert 'INIT="results/qcfs-scratch/vgg16_speck_if_L4_k5_s42_float_bnref.pth"' in text
        assert 'OUTJ="results/s2/vgg16_speck_if_L4_k5_s42_qat_bnref.json"' in text
        assert "_relu" not in text and "--L=4 " in text


def test_float_stage_progressive_from_another_L():
    # --prog-from-L 4 on the QCFS float stage: each arm starts from the same arch and seed's L = 4 stage-1 checkpoint
    with tempfile.TemporaryDirectory() as d:
        paths = write_sweep(["--stage", "float", "--methods", "QCFS", "--archs", "vgg16_speck", "--seeds", "42",
                             "--k", "5", "--Ls", "2", "--act", "qcfs", "--anchor-dir", "results/stage1",
                             "--prog-from-L", "4", "--out", d, "--name", "t"])
        text = paths[0].read_text()
        assert 'INIT="results/stage1/vgg16_speck_if_L4_k5_s42_float_bnref.pth"' in text
        assert '--init-from="$INIT"' in text and "--L=2 " in text
        assert "vgg16_speck_if_L2_k5_s42_float_bnref.pth" in text
        assert "anchor $INIT missing" in text                     # the arm fails early if the L = 4 network is absent


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
