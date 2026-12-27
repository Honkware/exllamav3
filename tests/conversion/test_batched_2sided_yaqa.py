"""CPU parity tests for batched two-sided YAQA MoE quantization in exllamav3-moe-batch.

Uses AST extraction of the real functions from `quantize.py` and `convert_model.py` when running
on CPU-only hosts without a compiled CUDA `exllamav3_ext`.
"""

from __future__ import annotations

import ast
import math
import os
import threading
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

pytestmark = pytest.mark.nogpu

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_funcs(rel_path: str, names: list[str], namespace: dict) -> dict:
    src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path)
    want = set(names)
    body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in want]
    found = {n.name for n in body}
    assert found == want, f"Missing {want - found} in {rel_path}"
    mod = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = dict(namespace)
    exec(compile(mod, rel_path, "exec"), ns)
    return ns


def _pack_upper_tri(mat: torch.Tensor) -> torch.Tensor:
    n = mat.shape[0]
    iu = torch.triu_indices(n, n)
    return mat[iu[0], iu[1]].contiguous()


def _unpack_sym(packed: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros((n, n), dtype=torch.float32)
    iu = torch.triu_indices(n, n)
    out[iu[0], iu[1]] = packed.float()
    out[iu[1], iu[0]] = packed.float()
    return out


def _had16(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < 16:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h * (16**-0.5)).to(dtype=dtype)


def _had_r_stub(x: torch.Tensor, _block: int) -> torch.Tensor:
    q = _had16(x.device, x.dtype)
    m = x.shape[-1] // 16
    orig = x.view(*x.shape[:-1], m, 16)
    orig.copy_(orig @ q)
    return x


def _had_l_stub(x: torch.Tensor, _block: int) -> torch.Tensor:
    q = _had16(x.device, x.dtype)
    m = x.shape[-2] // 16
    orig = x.view(*x.shape[:-2], m, 16, x.shape[-1])
    orig.copy_(q @ orig)
    return x


def _build_qlib_ns():
    perm = torch.randperm(256, generator=torch.Generator().manual_seed(99))
    perm_i = torch.argsort(perm)
    base_ns = {
        "torch": torch,
        "had_n": 16,
        "NO_SWAP": True,
        "ProgressBar": object,
        "load_linalg": lambda _d: None,
        "_batch_chunk_elems": lambda _d: 10**9,
        "device_mem_info": lambda _d: (64 * 1024**3, 64 * 1024**3),
        "blockwise_preapply_had_r_": _had_r_stub,
        "blockwise_preapply_had_l_": _had_l_stub,
        "save_failed_cholesky": lambda *_a, **_kw: None,
        "free_mem": lambda: None,
        "tensor_core_perm": lambda _d: perm,
        "tensor_core_perm_i": lambda _d: perm_i,
        "quantize_tiles_multigpu": _fake_quant_tiles,
        "get_quant_stream": lambda _d: None,
    }
    ns = _load_funcs(
        "exllamav3/modules/quant/exl3_lib/quantize.py",
        ["block_ldl", "prepare_H_out", "prepare_H_out_batch", "ldlq_2hess_batched"],
        base_ns,
    )
    return types.SimpleNamespace(**ns), perm, perm_i


def _build_cm_ns():
    base_ns = {
        "os": os,
        "threading": threading,
        "torch": torch,
        "safe_open": safe_open,
        "unpack_sym": _unpack_sym,
    }
    ns = _load_funcs(
        "exllamav3/conversion/convert_model.py",
        ["_HoutLayerCache", "group_quant_linears"],
        base_ns,
    )
    return types.SimpleNamespace(**ns)


def _fake_quant_tiles(tiles: torch.Tensor, _qa: dict):
    scaled = torch.clamp(torch.round(tiles * 8.0), -127.0, 127.0)
    return scaled / 8.0, scaled.to(torch.int16)


def _ref_ldlq_2hess_cpu(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    tile_quant_fn,
    quant_args: dict,
    perm: torch.Tensor,
    perm_i: torch.Tensor,
):
    device = L_in.device
    size_k, size_n = weight.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16
    Lk = L_in.clone()
    Lk.diagonal().fill_(1.0)
    Ln = L_out.clone()
    Ln.diagonal().fill_(1.0)
    F = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros_like(weight)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.int16, device=device)
    W4 = weight.view(tiles_k, 16, tiles_n, 16)
    Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    F4 = F.view(tiles_k, 16, tiles_n, 16)
    ar16 = torch.arange(16, device=device)

    steps = tiles_k + tiles_n - 1
    for s in range(steps - 1, -1, -1):
        a = torch.arange(max(0, s - (tiles_n - 1)), min(tiles_k - 1, s) + 1, device=device)
        c = s - a
        tiles = (W4[a, :, c, :] + F4[a, :, c, :]).reshape(-1, 256)
        quant_w, quant_i = tile_quant_fn(tiles[:, perm].contiguous(), quant_args)
        quant_w = quant_w[:, perm_i].view(-1, 16, 16)
        Q4[a, :, c, :] = quant_w
        encoded[a, c] = quant_i
        if s > 0:
            dE = W4[a, :, c, :] - quant_w
            rows = (a.unsqueeze(1) * 16 + ar16).flatten()
            cols = c.unsqueeze(1) * 16 + ar16
            k_hi = int(a.max().item()) * 16 + 16
            n_hi = int(c.max().item()) * 16 + 16
            right = torch.bmm(dE, Ln[cols][:, :, :n_hi])
            F[:k_hi, :n_hi].addmm_(Lk[rows, :k_hi].T, right.reshape(-1, n_hi))
    return weight_q, encoded


def test_prepare_H_out_batch_matches_sequential_shared_and_distinct() -> None:
    qlib, _perm, _perm_i = _build_qlib_ns()
    torch.manual_seed(17)
    B, n = 6, 64
    dev = torch.device("cpu")

    def _make_spd(seed_off: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(100 + seed_off)
        a = torch.randn((n, n), generator=g, dtype=torch.float32)
        return a.T @ a + 0.5 * torch.eye(n)

    # 1. Shared H_out (e.g. symlinked down_proj) with DISTINCT per-expert sv vectors
    h_shared = _make_spd(0)
    svs = [torch.randn((1, n)).sign().clamp(min=0.0) * 2.0 - 1.0 for _ in range(B)]
    svs = [s * torch.linspace(0.5, 2.0, n).unsqueeze(0) for s in svs]
    qas = [{"sigma_reg_out": 0.025 if i % 2 == 0 else 0.10, "key": f"e{i}.down"} for i in range(B)]
    batch_shared = qlib.prepare_H_out_batch([h_shared] * B, svs, qas, dev, shared_H_out=True)
    for i in range(B):
        seq_l, _ = qlib.prepare_H_out(h_shared, svs[i], qas[i], False, dev)
        assert torch.allclose(batch_shared[i], seq_l, atol=1e-4, rtol=1e-4), (
            f"shared mismatch at {i}: max={(batch_shared[i] - seq_l).abs().max().item()}"
        )

    # 2. Distinct H_out (e.g. gate/up experts)
    hos = [_make_spd(i + 1) for i in range(B)]
    batch_dist = qlib.prepare_H_out_batch(hos, svs, qas, dev, shared_H_out=False)
    for i in range(B):
        seq_l, _ = qlib.prepare_H_out(hos[i], svs[i], qas[i], False, dev)
        assert torch.allclose(batch_dist[i], seq_l, atol=1e-4, rtol=1e-4), (
            f"distinct mismatch at {i}: max={(batch_dist[i] - seq_l).abs().max().item()}"
        )

    # 3. Non-PD matrix triggers per-item fallback strictly for the failing index
    hos_bad = list(hos)
    hos_bad[2] = -torch.eye(n, dtype=torch.float32)
    fallback_calls: list[str] = []

    def _spy_seq(ho, sv, qa, verbose, device):
        fallback_calls.append(qa["key"])
        return torch.zeros((n, n), dtype=torch.float32), ho

    with patch.dict(qlib.prepare_H_out_batch.__globals__, {"prepare_H_out": _spy_seq}):
        res_fb = qlib.prepare_H_out_batch(hos_bad, svs, qas, dev, shared_H_out=False)
    assert fallback_calls == ["e2.down"]
    assert torch.allclose(res_fb[0], batch_dist[0], atol=1e-5)
    assert torch.allclose(res_fb[5], batch_dist[5], atol=1e-5)


def test_ldlq_2hess_batched_exact_parity() -> None:
    qlib, perm, perm_i = _build_qlib_ns()
    torch.manual_seed(29)

    for B, k, n, shared_in in [(4, 32, 48, False), (5, 48, 32, True), (3, 64, 64, False)]:
        W = torch.randn((B, k, n), dtype=torch.float32) * 0.5
        Li_raw = torch.randn((1 if shared_in else B, k, k), dtype=torch.float32) * 0.05
        Li = torch.tril(Li_raw, diagonal=-1)
        for t in range(k // 16):
            Li[:, t * 16 : (t + 1) * 16, t * 16 : (t + 1) * 16] = 0.0
        Lo_raw = torch.randn((B, n, n), dtype=torch.float32) * 0.05
        Lo = torch.tril(Lo_raw, diagonal=-1)
        for t in range(n // 16):
            Lo[:, t * 16 : (t + 1) * 16, t * 16 : (t + 1) * 16] = 0.0

        qa = {"devices": []}
        wq_b, enc_b = qlib.ldlq_2hess_batched(W, Li, Lo, qa, tile_quant_fn=_fake_quant_tiles)

        for i in range(B):
            li_i = Li[0] if shared_in else Li[i]
            wq_s, enc_s = _ref_ldlq_2hess_cpu(W[i], li_i, Lo[i], _fake_quant_tiles, qa, perm, perm_i)
            assert torch.equal(enc_b[i], enc_s), f"encoded mismatch shape={(B,k,n,shared_in)} i={i}"
            assert torch.allclose(wq_b[i], wq_s, atol=1e-6), (
                f"wq mismatch shape={(B,k,n,shared_in)} i={i}: max={(wq_b[i] - wq_s).abs().max().item()}"
            )
            rfn_b = float((W[i] - wq_b[i]).norm() / W[i].norm())
            rfn_s = float((W[i] - wq_s).norm() / W[i].norm())
            assert abs(rfn_b - rfn_s) < 1e-6
            sqnr_b = -20.0 * math.log10(max(rfn_b, 1e-12))
            sqnr_s = -20.0 * math.log10(max(rfn_s, 1e-12))
            assert abs(sqnr_b - sqnr_s) < 1e-3


def test_group_quant_linears_and_hout_cache_symlink_dedup(tmp_path: Path) -> None:
    cm = _build_cm_ns()

    def _lin(key: str, k: int, n: int, qmap: str):
        return types.SimpleNamespace(key=key, in_features=k, out_features=n, qmap=qmap)

    downs = [_lin(f"layers.0.mlp.experts.{e}.down_proj", 512, 64, f"d{e}") for e in range(4)]
    gates = [_lin(f"layers.0.mlp.experts.{e}.gate_proj", 64, 512, "shared_g") for e in range(4)]
    gdn_in = _lin("layers.0.linear_attn.in_proj_qkv", 64, 512, "shared_g")
    q_proj = _lin("layers.0.self_attn.q_proj", 64, 128, "shared_a")
    k_proj = _lin("layers.0.self_attn.k_proj", 64, 64, "shared_a")

    all_ls = downs + gates + [gdn_in, q_proj, k_proj]
    strategy = {l.key: 3.0 for l in all_ls}
    capture_H = {l.qmap: {} for l in all_ls}
    hout_keys = {l.key for l in downs + gates + [q_proj, k_proj]}

    groups = cm.group_quant_linears(all_ls, strategy, capture_H, max_stack=16, hout_keys=hout_keys)
    grp_keys = [sorted(l.key for l in g) for g in groups]

    # All 4 down_proj grouped together; all 4 gate_proj grouped together;
    # gdn_in (no hout) NEVER mixes with gate_proj; unique-shape q/k stay singletons.
    assert sorted(l.key for l in downs) in grp_keys
    assert sorted(l.key for l in gates) in grp_keys
    assert [gdn_in.key] in grp_keys
    assert [q_proj.key] in grp_keys
    assert [k_proj.key] in grp_keys

    # Symlink deduplication: shared _shared_layer_0_experts_down.safetensors unpacked ONCE.
    shared_mat = torch.eye(64, dtype=torch.float32) * 3.0
    shared_path = tmp_path / "_shared_layer_0_experts_down.safetensors"
    save_file({"hout": _pack_upper_tri(shared_mat)}, str(shared_path))
    for l in downs:
        os.symlink("_shared_layer_0_experts_down.safetensors", tmp_path / f"{l.key}.safetensors")

    unpack_calls = [0]

    def _spy_unpack(packed: torch.Tensor, n: int) -> torch.Tensor:
        unpack_calls[0] += 1
        return _unpack_sym(packed, n)

    with patch.dict(cm._HoutLayerCache.get.__globals__, {"unpack_sym": _spy_unpack}):
        cache = cm._HoutLayerCache({"hessians": str(tmp_path)}, downs, {l.key for l in downs})
        objs = [cache.get(l) for l in downs]
        assert unpack_calls[0] == 1
        assert all(o is objs[0] for o in objs)
        assert torch.allclose(objs[0], shared_mat)
        cache.release(downs[:2])
        assert len(cache.cache) == 1
        cache.release(downs[2:])
        assert len(cache.cache) == 0


def test_hadamard_load_constants_thread_safe() -> None:
    import concurrent.futures
    import glob

    had_path = _REPO_ROOT / "exllamav3" / "util" / "hadamard.py"
    src = had_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(had_path))
    # Drop the relative ext import so the module runs on CPU-only devboxes.
    tree.body = [n for n in tree.body if not isinstance(n, ast.ImportFrom) or n.level == 0]
    ns = {"__file__": str(had_path), "ext": types.SimpleNamespace(), "glob": glob}
    exec(compile(tree, str(had_path), "exec"), ns)

    barrier = threading.Barrier(16)

    def _worker(_i: int):
        barrier.wait()
        h = ns["get_hadamard"](128)
        assert h is not None and h.shape == (128, 128)
        assert ns["primes"] is not None and len(ns["primes"]) > 0
        return h

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        mats = list(pool.map(_worker, range(16)))
    assert all(torch.equal(m, mats[0]) for m in mats)


def test_resume_preserves_out_scales_and_probe_handles_mixed_dir(tmp_path: Path) -> None:
    cm_src = (_REPO_ROOT / "exllamav3" / "conversion" / "convert_model.py").read_text(
        encoding="utf-8"
    )
    # 1. Confirm --out_scales defaults to None and resume preserves saved out_scales_hessian.
    assert 'group.add_argument("--out_scales", type = str, default = None' in cm_src
    assert 'if args.out_scales is not None:' in cm_src
    assert 'if "out_scales_hessian" not in in_args:' in cm_src

    # 2. Verify mixed diag-only linear_attn.in_proj_qkv (alphabetically first) + full-hout down_proj detects ext_hout=True.
    save_file({"hout_diag": torch.ones((8,), dtype=torch.float32)}, str(tmp_path / "layers.0.linear_attn.in_proj_qkv.safetensors"))
    save_file(
        {"hout": _pack_upper_tri(torch.eye(8, dtype=torch.float32)), "hout_diag": torch.ones((8,), dtype=torch.float32)},
        str(tmp_path / "layers.0.mlp.experts.0.down_proj.safetensors"),
    )
    probes = [f for f in sorted(os.listdir(tmp_path)) if f.endswith(".safetensors") and "layers." in f]
    assert "in_proj_qkv" in probes[0]
    ext_hin = False
    ext_hout = False
    for probe in probes:
        with safe_open(str(tmp_path / probe), framework="pt", device="cpu") as f:
            keys = f.keys()
            ext_hin = ext_hin or ("hin" in keys)
            ext_hout = ext_hout or ("hout" in keys)
        if ext_hin and ext_hout:
            break
    assert ext_hout is True
    assert ext_hin is False
