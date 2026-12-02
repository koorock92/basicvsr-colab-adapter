import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import lmdb
import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paired_data import PairedShard
from staging import Stager, save_checkpoint
from stage_assets import stage
from train import microbatches, update_lr, sample_stream
from precision import keep_spynet_fp32




def test_amp_flow_wrapper_keeps_checkpoint_keys_and_gradients():
    class TinyFlow(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, reference, support):
            return (reference + support) * self.weight

    model = torch.nn.Module()
    model.spynet = TinyFlow()
    original_keys = list(model.state_dict())
    keep_spynet_fp32(model)
    keep_spynet_fp32(model)
    output = model.spynet(
        torch.ones(2, dtype=torch.float16), torch.ones(2, dtype=torch.float16)
    )
    assert output.dtype == torch.float32
    output.sum().backward()
    assert model.spynet.weight.grad.item() == 4
    assert list(model.state_dict()) == original_keys


def encoded(array):
    output = BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return output.getvalue()


def make_pair(tmp_path):
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    for path in (hr, lr):
        path.mkdir()
    h = lmdb.open(str(hr), map_size=8 * 1024**2)
    l = lmdb.open(str(lr), map_size=8 * 1024**2)
    with h.begin(write=True) as ht, l.begin(write=True) as lt:
        ht.put(b"__lists__/sep_trainlist.txt", b"00001/0001\n00001/0002\n")
        for clip in ("00001/0001", "00001/0002"):
            for frame in range(1, 8):
                a = np.random.RandomState(frame).randint(
                    0, 256, (68, 70, 3), dtype=np.uint8
                )
                ht.put(
                    f"sequences/{clip}/im{frame}.png".encode(),
                    encoded(a.repeat(4, 0).repeat(4, 1)),
                )
                lt.put(f"{clip}/im{frame}".encode(), encoded(a))
    h.close()
    l.close()
    return hr, lr


def test_paired_crop_reverse_and_resume(tmp_path):
    hr, lr = make_pair(tmp_path)
    dataset = PairedShard(hr, lr, epoch=2, position=1)
    first = dataset[0]
    second = dataset[1]
    assert first["lq"].shape == (14, 3, 64, 64)
    assert first["gt"].shape == (14, 3, 256, 256)
    assert torch.equal(first["gt"][:, :, ::4, ::4], first["lq"])
    assert torch.equal(first["lq"][:7], first["lq"][7:].flip(0))
    dataset.close()
    resumed = PairedShard(hr, lr, epoch=2, position=1, offset=1)
    assert resumed[0]["key"] == second["key"]
    assert torch.equal(resumed[0]["gt"], second["gt"])
    resumed.close()


def test_accumulation_matches_full_batch_even_across_boundary():
    def stream():
        for i in range(8):
            yield {
                "lq": torch.tensor([float(i)]),
                "gt": torch.tensor([float(i * 2)]),
                "cursor": (1, i // 3, i % 3 + 1),
            }

    model = torch.nn.Linear(1, 1)
    other = torch.nn.Linear(1, 1)
    other.load_state_dict(model.state_dict())
    for x, y, c, n in microbatches(iter(stream()), 8, 2):
        ((model(x) - y).square().mean() * (n / 8)).backward()
    rows = list(stream())
    x = torch.stack([r["lq"] for r in rows])
    y = torch.stack([r["gt"] for r in rows])
    (other(x) - y).square().mean().backward()
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-5)
    assert c == (1, 2, 2)


def test_staging_resume_and_protected_eviction(tmp_path):
    source, cache = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    cache.mkdir()
    (source / "a").mkdir()
    (source / "a/data.mdb").write_bytes(b"abcdef")
    partial = cache / ".a.copying"
    partial.mkdir()
    (partial / "data.mdb").write_bytes(b"abc")
    stager = Stager(source, cache, reserve_gib=0)
    try:
        assert (stager.get("a") / "data.mdb").read_bytes() == b"abcdef"
        with pytest.raises(ValueError):
            stager.path("../source")
        stager.protected = {"a"}
        stager.reserve = 10**30
        with pytest.raises(RuntimeError):
            stager.make_space(1)
        assert (cache / "a/data.mdb").exists()
    finally:
        stager.close()


def test_chunk_resume_and_hash_rejection(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    parts = []
    for i, block in enumerate((b"abc", b"def")):
        name = f"p{i}"
        (source / name).write_bytes(block)
        parts.append(
            {
                "name": name,
                "size": len(block),
                "sha256": hashlib.sha256(block).hexdigest(),
            }
        )
    (source / "parts.json").write_text(
        json.dumps(
            {"size": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest(), "parts": parts}
        )
    )
    (target / "data.mdb.partial").write_bytes(b"abcBAD")
    stage(source, target)
    assert (target / "data.mdb").read_bytes() == b"abcdef"
    (target / "data.mdb").unlink()
    (source / "p1").write_bytes(b"BAD")
    with pytest.raises(RuntimeError, match="Upload integrity"):
        stage(source, target)


def test_whole_lmdb_resume_and_checksum_gate(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "data.mdb").write_bytes(b"abcdef")
    (target / "data.mdb.partial").write_bytes(b"abc")
    expected = {"size": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest()}
    stage(source, target, expected)
    assert (target / "data.mdb").read_bytes() == b"abcdef"
    assert json.loads((target / "verified.json").read_text()) == expected
    (target / "data.mdb").unlink()
    (source / "data.mdb").write_bytes(b"BADBAD")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        stage(source, target, expected)


def test_checkpoint_retains_previous_and_optimizer_state(tmp_path):
    path = tmp_path / "last.pt"
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 1)).sum().backward()
    opt.step()
    save_checkpoint(path, {"update": 1, "optimizer": opt.state_dict()})
    save_checkpoint(path, {"update": 2, "optimizer": opt.state_dict()})
    assert torch.load(path)["update"] == 2
    assert torch.load(path.with_suffix(".previous.pt"))["update"] == 1
    assert torch.load(path)["optimizer"]["state"]


def test_learning_rate_matches_basicsr_cosine():
    a = torch.nn.Parameter(torch.ones(1))
    b = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.Adam([{"params": [a]}, {"params": [b]}])
    config = {
        "lr": 2e-4,
        "eta_min": 1e-7,
        "flow_lr_mul": 0.125,
        "total_updates": 300000,
    }
    update_lr(opt, 1, config)
    assert opt.param_groups[0]["lr"] == config["lr"]
    assert opt.param_groups[1]["lr"] == config["lr"] * config["flow_lr_mul"]
    update_lr(opt, 300000, config)
    assert all(abs(g["lr"] - 1e-7) < 1e-12 for g in opt.param_groups)


def test_stream_cursor_crosses_shard_and_resumes_exactly(tmp_path):
    import shutil

    hr, lr = make_pair(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    shutil.copytree(hr, source / "s0")
    shutil.copytree(hr, source / "s1")
    manifest = {
        "train_shards": [{"name": "s0", "samples": 2}, {"name": "s1", "samples": 2}]
    }
    config = {"seed": 0, "gt_size": 256, "flip_sequence": True}
    stream = sample_stream(
        source, lr, manifest, tmp_path / "cache", (1, 0, 0), config, 0
    )
    rows = [next(stream) for _ in range(3)]
    expected = next(stream)
    cursor = rows[-1]["cursor"]
    stream.close()
    resumed = sample_stream(
        source, lr, manifest, tmp_path / "cache", tuple(cursor), config, 0
    )
    actual = next(resumed)
    assert actual["key"] == expected["key"]
    assert actual["cursor"] == expected["cursor"]
    assert torch.equal(actual["lq"], expected["lq"])
    assert torch.equal(actual["gt"], expected["gt"])
    resumed.close()


def test_environment_archive_rejects_traversal_and_external_links(
    tmp_path, monkeypatch
):
    import tarfile
    import environment_cache as cache

    monkeypatch.setattr(cache, "ROOT", tmp_path / "content")
    for name, relative in [
        ("ENV", "tmp/env"),
        ("PYTHONS", "tmp/python"),
        ("SOURCE", "BasicSR"),
    ]:
        monkeypatch.setattr(cache, name, cache.ROOT / relative)
    for index, member in enumerate(
        [tarfile.TarInfo("../outside"), tarfile.TarInfo("tmp/env/python")]
    ):
        if index == 1:
            member.type = tarfile.SYMTYPE
            member.linkname = "/etc/passwd"
        path = tmp_path / f"bad{index}.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            archive.addfile(member)
        with pytest.raises(ValueError, match="Unsafe environment"):
            cache.restore(path)
