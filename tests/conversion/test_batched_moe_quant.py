"""Unit tests for batched MoE quantization improvements (CPU-runnable, zero GPU required)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file


def _ensure_ext_stub() -> None:
    """Install a minimal exllamav3.ext stub on hosts without the compiled CUDA extension."""
    if "exllamav3.ext" in sys.modules:
        return
    try:
        import exllamav3.ext  # noqa: F401
        return
    except Exception:
        pass

    ext_mod = types.ModuleType("exllamav3.ext")
    class _ExtStub:
        def __getattr__(self, _name: str):
            return lambda *a, **kw: None

    ext_ns = _ExtStub()

    def _mock_pack_trellis(packed: torch.Tensor, encoded: torch.Tensor, K: int) -> None:
        # Deterministic reversible projection encoding tile position and values.
        packed.copy_(encoded[..., : packed.shape[-1]])

    def _mock_pack_trellis_frac(packed: torch.Tensor, encoded: torch.Tensor, ka: int, mask: int) -> None:
        packed.copy_(encoded[..., : packed.shape[-1]])

    def _mock_had_r_128(x_in, x_out, *args) -> None:
        x_out.copy_(x_in)

    ext_ns.pack_trellis = _mock_pack_trellis
    ext_ns.pack_trellis_frac = _mock_pack_trellis_frac
    ext_ns.had_r_128 = _mock_had_r_128
    ext_ns.had_l_128 = _mock_had_r_128
    ext_ns.silu_mul = lambda g, u, a, *args: a.copy_((torch.nn.functional.silu(g) * u).to(a.dtype))
    ext_ns.gelu_mul = lambda g, u, a, *args: a.copy_((torch.nn.functional.gelu(g) * u).to(a.dtype))
    ext_ns.relu2_mul = lambda g, u, a, *args: a.copy_((torch.square(torch.relu(g)) * u).to(a.dtype))
    ext_ns.silu_oai_mul = lambda g, u, a, *args: a.copy_((torch.nn.functional.silu(g) * u).to(a.dtype))
    ext_ns.relu_mul = lambda g, u, a, *args: a.copy_((torch.relu(g) * u).to(a.dtype))
    ext_ns.clamped_relu2_mul = lambda u, _u, a, limit: a.copy_(
        torch.square(torch.relu(limit * torch.tanh(u.float() / limit))).to(a.dtype)
    )
    ext_ns.exl3_moe_cpu_core_order = lambda: ([0], 1)
    ext_ns.exl3_moe_cpu_supported_tiers = lambda: []
    ext_mod.exllamav3_ext = ext_ns
    ext_mod.is_rocm = False
    ext_mod.cuda_ext_version = "stub"
    sys.modules["exllamav3.ext"] = ext_mod

    if "tokenizers" not in sys.modules:
        try:
            import tokenizers  # noqa: F401
        except ModuleNotFoundError:
            tok_mod = types.ModuleType("tokenizers")
            tok_mod.Tokenizer = type("Tokenizer", (), {})
            tok_mod.models = types.SimpleNamespace()
            tok_mod.decoders = types.SimpleNamespace()
            sys.modules["tokenizers"] = tok_mod

    if "triton" not in sys.modules:
        try:
            import triton  # noqa: F401
        except ModuleNotFoundError:
            triton_mod = types.ModuleType("triton")
            triton_mod.jit = lambda fn = None, **kw: fn if fn is not None else (lambda f: f)
            triton_mod.autotune = lambda **kw: (lambda f: f)
            triton_mod.Config = lambda *a, **kw: None
            triton_mod.cdiv = lambda a, b: (a + b - 1) // b
            triton_tl = types.ModuleType("triton.language")
            triton_tl.constexpr = int
            triton_mod.language = triton_tl
            sys.modules["triton"] = triton_mod
            sys.modules["triton.language"] = triton_tl


_ensure_ext_stub()

from exllamav3.conversion import convert_model, moe_affinity  # noqa: E402
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP  # noqa: E402
from exllamav3.modules.quant.exl3_lib import quantize as exl3_quantize  # noqa: E402


def _fake_linear(key: str, qmap: str, k: int = 1024, n: int = 2048):
    return types.SimpleNamespace(key = key, qmap = qmap, in_features = k, out_features = n)


def test_linear_has_hout_and_group_singletons(tmp_path: Path) -> None:
    hess_dir = tmp_path / "hess"
    hess_dir.mkdir()
    save_file({"hin": torch.zeros((4, 4)), "hout": torch.zeros((4, 4))}, str(hess_dir / "layers.0.attn.q_proj.safetensors"))
    save_file({"hin": torch.zeros((4, 4))}, str(hess_dir / "layers.0.mlp.experts.0.w1.safetensors"))

    l_q = _fake_linear("layers.0.attn.q_proj", "q0", k = 1024, n = 1024)
    l_k = _fake_linear("layers.0.attn.k_proj", "q0", k = 1024, n = 1024)
    l_e0 = _fake_linear("layers.0.mlp.experts.0.w1", "e0", k = 1024, n = 1024)
    l_e1 = _fake_linear("layers.0.mlp.experts.1.w1", "e1", k = 1024, n = 1024)
    # Missing file
    l_miss = _fake_linear("layers.0.mlp.experts.2.w1", "e2", k = 1024, n = 1024)

    args_on = {"hessians_two_sided": True, "hessians": str(hess_dir)}
    args_off = {"hessians_two_sided": False, "hessians": str(hess_dir)}

    assert convert_model._linear_has_hout(args_on, l_q) is True
    assert convert_model._linear_has_hout(args_on, l_e0) is False
    assert convert_model._linear_has_hout(args_on, l_miss) is False
    assert convert_model._linear_has_hout(args_off, l_q) is False

    # Only l_q is isolated; MoE experts still batch up to max_stack=64.
    experts = [_fake_linear(f"e.{i}.w1", f"qm.{i}", k = 1024, n = 1024) for i in range(70)]
    linears = [l_q, l_k, l_e0, l_e1, *experts]
    strategy = {l.key: 3 for l in linears}
    capture_H = {l.qmap: {} for l in linears}
    singletons = {id(l_q)}

    groups = convert_model.group_quant_linears(linears, strategy, capture_H, max_stack = 64, singletons = singletons)
    assert [l_q] in groups
    # 73 non-hout loners (l_k + l_e0 + l_e1 + 70 experts) -> [64, 9]
    loner_sizes = sorted(len(g) for g in groups if l_q not in g)
    assert loner_sizes == [9, 64]

    # _adaptive_max_stack tiers
    with patch.object(convert_model, "device_mem_info", return_value = (64 * (1 << 30), 0)):
        assert convert_model._adaptive_max_stack([0]) == 64
    with patch.object(convert_model, "device_mem_info", return_value = (30 * (1 << 30), 0)):
        assert convert_model._adaptive_max_stack([0]) == 32
    with patch.object(convert_model, "device_mem_info", return_value = (12 * (1 << 30), 0)):
        assert convert_model._adaptive_max_stack([0]) == 16


def _ref_affinity_H(X: torch.Tensor, S: torch.Tensor, W: torch.Tensor, H_shared: torch.Tensor, e: int, p: float, eps: float):
    n = X.shape[0]
    hit = S == e
    rows = hit.any(dim = 1).nonzero().flatten()
    if p <= 0 or rows.numel() == 0:
        return H_shared.clone()
    B = torch.zeros((X.shape[1], X.shape[1]), dtype = torch.float, device = X.device)
    xc = X.index_select(0, rows).float()
    wc = (W.index_select(0, rows).float() * hit.index_select(0, rows)).sum(dim = 1, keepdim = True).clamp_min_(0)
    B.addmm_((xc * wc).T, xc)
    return B.div_(n).add_(H_shared, alpha = eps * p)


@pytest.mark.parametrize("gated", [True, False])
def test_moe_affinity_csr_matches_reference(gated: bool) -> None:
    torch.manual_seed(23)
    num_experts = 20
    n_tok = 64
    d_in = 16
    top_k = 3
    eps = 0.05

    X = torch.randn((n_tok, d_in), dtype = torch.half)
    S = torch.randint(0, num_experts - 2, (n_tok, top_k))
    # Force duplicate expert slots inside token rows and keep experts 18, 19 cold.
    S[0, 1] = S[0, 0]
    S[5, 2] = S[5, 0]
    W = torch.rand((n_tok, top_k), dtype = torch.half) + 0.05
    H_raw = torch.randn((d_in, d_in), dtype = torch.float)
    H_shared = H_raw.T @ H_raw + 0.5 * torch.eye(d_in)
    psum = torch.zeros((num_experts,), dtype = torch.float)
    for e in range(num_experts):
        psum[e] = (W.float() * (S == e)).sum()

    ups = [_fake_linear(f"m.experts.{e}.up", "m.input", d_in, d_in) for e in range(num_experts)]
    gates = [_fake_linear(f"m.experts.{e}.gate", "m.input", d_in, d_in) for e in range(num_experts)] if gated else []
    linears = list(ups) + list(gates)

    fake_mlp = object.__new__(BlockSparseMLP)
    fake_mlp.key = "m"
    fake_mlp.gated = gated
    fake_mlp.ups = ups
    fake_mlp.gates = gates

    capture_H = {"m.input": {"H": H_shared.clone() * 4.0, "count": 4.0, "packed": False}}
    store = {
        "eps": eps,
        "layers": {"m": {"x": [X], "sel": [S], "w": [W], "psum": psum, "rows": n_tok}},
    }

    captured_H: dict[int, torch.Tensor] = {}

    def _quant_fn(sub, local):
        for lin in sub:
            e_id = int(lin.key.split(".")[2])
            captured_H[e_id] = local[lin.qmap]["H"].clone()

    with patch.object(moe_affinity, "EXPERT_BATCH", 8):
        leftover = moe_affinity.quantize_gate_up([fake_mlp], linears, capture_H, store, _quant_fn, torch.device("cpu"))

    assert leftover == []
    assert len(captured_H) == num_experts
    # Original qmaps must be restored.
    assert all(lin.qmap == "m.input" for lin in linears)

    p_mean = psum / n_tok
    for e in range(num_experts):
        ref = _ref_affinity_H(X, S, W, H_shared, e, float(p_mean[e].item()), eps)
        assert torch.allclose(captured_H[e], ref, rtol = 1e-5, atol = 1e-5), f"mismatch on expert {e}"


def test_batched_pack_trellis_reshape_parity() -> None:
    torch.manual_seed(5)
    B, tk, tn, tw = 4, 3, 5, 256
    qa = {"K": 3}
    dev = "cuda" if (torch.cuda.is_available() and hasattr(exl3_quantize.ext, "__file__")) else "cpu"
    encodeds = [torch.randint(-100, 100, (tk, tn, tw), dtype = torch.int16, device = dev) for _ in range(B)]

    serial = [exl3_quantize.pack_trellis(e.contiguous(), qa) for e in encodeds]
    enc_stack = torch.stack(encodeds, dim = 0).contiguous()
    packed_all = exl3_quantize.pack_trellis(enc_stack.view(B * tk, tn, tw), qa)
    batched = [p.contiguous() for p in packed_all.view(B, tk, tn, -1).unbind(0)]

    for s_t, b_t in zip(serial, batched):
        assert torch.equal(s_t, b_t)


def test_get_temp_buffers_frac_and_batch_chunk_elems() -> None:
    exl3_quantize.clear_temp_buffers()
    fake_props_5090 = types.SimpleNamespace(multi_processor_count = 170)
    fake_props_h200 = types.SimpleNamespace(multi_processor_count = 132)

    orig_zeros = torch.zeros
    orig_empty = torch.empty

    def _fake_device(dev):
        return types.SimpleNamespace(type = "cuda", index = 0)

    def _fake_zeros(shape, dtype, device):
        return orig_zeros(shape, dtype = dtype, device = "cpu")

    def _fake_empty(shape, dtype, device):
        return orig_empty(shape, dtype = dtype, device = "cpu")

    # Test CPU fallback returns 128 and base chunk.
    tc_cpu, te_cpu = exl3_quantize.get_temp_buffers_frac("cpu", 3)
    assert tc_cpu.shape[0] == 128 and te_cpu.shape[0] == 128
    assert exl3_quantize._batch_chunk_elems("cpu") == (32 << 20)

    with (
        patch.object(exl3_quantize.torch, "device", side_effect = _fake_device),
        patch.object(exl3_quantize.torch, "zeros", side_effect = _fake_zeros),
        patch.object(exl3_quantize.torch, "empty", side_effect = _fake_empty),
    ):
        # 16 GB low VRAM, 128 SMs
        exl3_quantize.clear_temp_buffers()
        with (
            patch.object(exl3_quantize.torch.cuda, "get_device_properties", return_value = types.SimpleNamespace(multi_processor_count = 128)),
            patch.object(exl3_quantize, "device_mem_info", return_value = (16 * (1 << 30), 0)),
        ):
            tc, te = exl3_quantize.get_temp_buffers_frac("fake_16g", 3)
            assert tc.shape[0] == 256 and te.shape[0] == 256
            assert exl3_quantize._batch_chunk_elems("fake_16g") == (256 << 20)

        # 32 GB 5090, 170 SMs
        exl3_quantize.clear_temp_buffers()
        with (
            patch.object(exl3_quantize.torch.cuda, "get_device_properties", return_value = fake_props_5090),
            patch.object(exl3_quantize, "device_mem_info", return_value = (32 * (1 << 30), 0)),
        ):
            tc2, te2 = exl3_quantize.get_temp_buffers_frac("fake_5090", 2)
            assert tc2.shape[0] == 170 and te2.shape[0] == 170
            tc3, te3 = exl3_quantize.get_temp_buffers_frac("fake_5090", 3)
            assert tc3.shape[0] == 340 and te3.shape[0] == 340

        # 140 GB H200, 132 SMs
        exl3_quantize.clear_temp_buffers()
        with (
            patch.object(exl3_quantize.torch.cuda, "get_device_properties", return_value = fake_props_h200),
            patch.object(exl3_quantize, "device_mem_info", return_value = (140 * (1 << 30), 0)),
        ):
            tc4, te4 = exl3_quantize.get_temp_buffers_frac("fake_h200", 3)
            assert tc4.shape[0] == 264 and te4.shape[0] == 264
    exl3_quantize.clear_temp_buffers()


def test_finalize_capture_h_keep_on_device() -> None:
    torch.manual_seed(9)
    d = 16
    a = torch.randn((d, d), dtype = torch.float32)
    H = a.T @ a + torch.eye(d)

    # Mock .cpu() call tracking while NO_SWAP is False.
    cpu_calls = {"n": 0}
    orig_block_ldl = exl3_quantize.block_ldl

    def _mock_block_ldl(h_mat, *args, **kwargs):
        return torch.zeros_like(h_mat), h_mat

    def _track_cpu(self, *args, **kwargs):
        cpu_calls["n"] += 1
        return self

    with (
        patch.object(exl3_quantize, "NO_SWAP", False),
        patch.object(exl3_quantize, "load_linalg", return_value = None),
        patch.object(exl3_quantize, "block_ldl", side_effect = _mock_block_ldl),
        patch.object(exl3_quantize, "preapply_had_l_", side_effect = lambda x, *a: x),
        patch.object(exl3_quantize, "blockwise_preapply_had_l_", side_effect = lambda x, *a: None),
        patch.object(exl3_quantize, "blockwise_preapply_had_r_", side_effect = lambda x, *a: None),
    ):
        hd_keep = {
            "H": H.clone(),
            "count": 1.0,
            "finalized": False,
            "device": torch.device("cpu"),
            "first_key": "k",
            "num_total": 100,
            "inf_nan": torch.zeros(2, dtype = torch.long),
        }
        orig_cpu = torch.Tensor.cpu
        with patch.object(torch.Tensor, "cpu", _track_cpu):
            exl3_quantize.finalize_capture_H(hd_keep, {"sigma_reg": 0.05}, False, keep_on_device = True)
            assert cpu_calls["n"] == 0
            hd_swap = {
                "H": H.clone(),
                "count": 1.0,
                "finalized": False,
                "device": torch.device("cpu"),
                "first_key": "k",
                "num_total": 100,
                "inf_nan": torch.zeros(2, dtype = torch.long),
            }
            exl3_quantize.finalize_capture_H(hd_swap, {"sigma_reg": 0.05}, False, keep_on_device = False)
            assert cpu_calls["n"] == 1
        assert orig_cpu is not None
    assert orig_block_ldl is not None


class _DummyLinear:
    def __init__(self, key: str, qmap: str, w: torch.Tensor):
        self.key = key
        self.qmap = qmap
        self.w = w
        self.in_features = w.shape[0]
        self.out_features = w.shape[1]

    def init_H_data(self, packed: bool = False):
        return {
            "H": torch.zeros((self.in_features, self.in_features), dtype = torch.float),
            "count": 0,
            "packed": False,
            "first_key": self.key,
            "num_total": 0,
            "inf_nan": torch.zeros(2, dtype = torch.long),
        }

    def capture_H(self, x: torch.Tensor, params: dict, bad_rows_out = None):
        cap = params["capture"]
        if self.qmap not in cap:
            cap[self.qmap] = self.init_H_data(False)
        hd = cap[self.qmap]
        hd["num_total"] += x.numel()
        if hd["first_key"] == self.key:
            xf = x.float()
            hd["H"].addmm_(xf.T, xf)
            if bad_rows_out is not None:
                bad_rows_out.zero_()
            else:
                hd["count"] += x.shape[0]

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        if "capture" in params:
            self.capture_H(x, params)
        return (x.float() @ self.w.float()).to(x.dtype)


@pytest.mark.parametrize("act_name", ["relu2", "clamped_relu2"])
def test_capture_all_experts_ungated_and_latent(act_name: str) -> None:
    torch.manual_seed(41)
    T, d_in, d_mid, d_out, num_exp, top_k = 10, 8, 6, 8, 4, 2
    x = torch.randn((T, d_in), dtype = torch.half)
    routed_sel = torch.randint(0, num_exp, (T, top_k))
    # Force duplicate slot in row 0 to verify scatter_ last-slot semantics.
    routed_sel[0, 1] = routed_sel[0, 0]
    routed_wt = torch.rand((T, top_k), dtype = torch.float) + 0.1

    ups = [_DummyLinear(f"m.e.{e}.w1", "m.input", torch.randn((d_in, d_mid))) for e in range(num_exp)]
    downs = [_DummyLinear(f"m.e.{e}.w2", f"m.e.{e}.down", torch.randn((d_mid, d_out))) for e in range(num_exp)]

    def _make_mlp():
        m = object.__new__(BlockSparseMLP)
        m.key = "m"
        m.gated = False
        m.num_experts = num_exp
        m.ups = ups
        m.gates = []
        m.downs = downs
        m.interm_dtype = torch.half
        m.activation_fn = act_name
        m.act_limit = 4.0
        m.act_limit2 = 0.0
        if act_name == "relu2":
            m.gateless_act = lambda t: torch.square(torch.relu(t))
        else:
            c = 4.0
            m.gateless_act = lambda t, _c = c: torch.square(torch.relu(_c * torch.tanh(t.float() / _c))).to(t.dtype)
        m._can_capture_cpp = lambda *a, **kw: False
        return m

    mlp = _make_mlp()
    cap_fast: dict = {}
    out_fast = torch.zeros((T, d_out), dtype = torch.float)
    sel_all = torch.arange(num_exp).unsqueeze(0).expand(T, -1)
    params_fast = {"capture": cap_fast, "capture_only": True, "activate_all_experts": True}

    mlp._capture_all_experts(
        x, sel_all, None, None, params_fast,
        routed_out = out_fast, routed_sel = routed_sel, routed_wt = routed_wt,
    )

    # Reference general path (scatter_ matches BlockSparseMLP.forward lines 1516-1521).
    routed_w_dense = torch.zeros((T, num_exp), dtype = torch.float)
    routed_w_dense.scatter_(1, routed_sel, routed_wt)
    cap_ref: dict = {}
    out_ref = torch.zeros((T, d_out), dtype = torch.float)
    params_ref = {"capture": cap_ref}
    no_cap = {}
    for e in range(num_exp):
        u = ups[e].forward(x, params_ref)
        a = mlp.gateless_act(u).half()
        downs[e].capture_H(a, params_ref)
        out_e = downs[e].forward(a, no_cap).float()
        out_ref += out_e * routed_w_dense[:, e : e + 1]

    assert torch.allclose(cap_fast["m.input"]["H"], cap_ref["m.input"]["H"], atol = 1e-4, rtol = 1e-4)
    assert cap_fast["m.input"]["count"] == cap_ref["m.input"]["count"]
    for e in range(num_exp):
        qk = f"m.e.{e}.down"
        assert torch.allclose(cap_fast[qk]["H"], cap_ref[qk]["H"], atol = 1e-4, rtol = 1e-4)
        assert cap_fast[qk]["count"] == cap_ref[qk]["count"]
    assert torch.allclose(out_fast, out_ref, atol = 1e-4, rtol = 1e-4)
