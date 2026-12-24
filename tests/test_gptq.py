# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GPTQ onto the BFP grids: results on the grid and no worse than rounding to nearest (torch
only, CPU)."""

import pytest
import torch

from tensix_bfp import gptq as gptq_module
from tensix_bfp.bfp import on_grid, quantize
from tensix_bfp.export import pack, symmetric, unpack
from tensix_bfp.gptq import (
    Hessian,
    check_inputs_kept,
    gptq,
    gptq_many,
    gptq_prep,
    gptq_search,
    growth,
    round_proj,
)


def problem(rows=64, cols=256, n=4096, seed=0):
    """A weight and the Hessian of correlated inputs with a few large channels."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols**0.5 + torch.eye(cols)
    x = torch.randn(n, cols, generator=g) @ mix
    x[:, :8] *= 10
    h = Hessian(cols)
    h.add(x)
    w = torch.randn(rows, cols, generator=g) * 0.05
    return w.to(torch.bfloat16).float(), h.get()


def loss(w, q, h):
    d = (q - w).double()
    return (d @ h.double() * d).sum().item()


def test_hessian_mean():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5000, 32, generator=g)
    h = Hessian(32)
    h.add(x[:3000])
    h.add(x[3000:])
    want = x.double().T @ x.double() / 5000
    assert torch.allclose(h.get().double(), want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_gptq_on_grid_and_better_than_rtn(fmt):
    w, h = problem()
    q = gptq(w, h, fmt, damp=0.01)[0]
    assert on_grid(q, fmt)
    assert loss(w, q, h) < loss(w, quantize(w, fmt), h)


def test_gptq_search_on_grid_and_better_than_rtn():
    w, h = problem(seed=2)
    prep = gptq_prep(h, True, 0.1)
    q = gptq_search(w, prep)
    assert on_grid(q, "bfp4")
    assert loss(w, q, h) < loss(w, quantize(w, "bfp4"), h)
    assert torch.equal(round_proj(w, "bfp4", prep, "exp"), q)
    assert torch.equal(round_proj(w, "bfp4", prep, "gptq"), gptq(w, None, "bfp4", prep=prep)[0])


def test_gptq_many_equals_gptq():
    preps, ws = [], []
    for s in range(3):
        w, h = problem(seed=10 + s)
        ws.append(w)
        preps.append(gptq_prep(h, True, 0.1))
    many = gptq_many(torch.stack(ws), preps, "bfp4")
    for w, prep, q in zip(ws, preps, many, strict=True):
        assert torch.equal(q, gptq(w, None, "bfp4", prep=prep)[0])


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_dead_columns_are_rounded_to_nearest(fmt):
    w, h = problem(seed=3)
    h[5, :] = 0
    h[:, 5] = 0
    prep = gptq_prep(h, True, 0.1)
    results = [gptq(w, h, fmt, damp=0.1)[0], *gptq_many(torch.stack([w, w]), [prep, prep], fmt)]
    if fmt == "bfp4":
        results.append(gptq_search(w, prep))
    for q in results:
        assert on_grid(q, fmt)
        assert torch.equal(q[:, 5], quantize(w, fmt)[:, 5])


def test_a_lost_input_channel_stops_gptq(monkeypatch):
    w, h = problem(seed=3)
    h[5, :] = 0
    h[:, 5] = 0
    prep = gptq_prep(h, True, 0.1)
    # without the rounding of channels that calibration never saw
    monkeypatch.setattr(gptq_module, "bfp_weight", lambda x, *a: torch.zeros_like(x))
    for run in (
        lambda: gptq(w, h, "bfp8"),
        lambda: gptq_many(torch.stack([w, w]), [prep, prep], "bfp4"),
        lambda: gptq_search(w, prep),
    ):
        with pytest.raises(ValueError, match="input channels lost all their weights"):
            run()


def test_check_inputs_kept():
    w, _ = problem()
    w[:, 0] = 0  # zero in the original too
    before = gptq_module.checked
    check_inputs_kept(w, w)
    check_inputs_kept(torch.stack([w, w]), torch.stack([w, w]))
    assert gptq_module.checked == before + 3
    q = w.clone()
    q[:, 7] = 0
    with pytest.raises(ValueError, match="1 input channels lost"):
        check_inputs_kept(torch.stack([w, w]), torch.stack([w, q]))
    w[3, 9] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        check_inputs_kept(w, w)


def test_pack_round_trip():
    g = torch.Generator().manual_seed(4)
    a = torch.randn(48, 48, generator=g)
    sym = a + a.T
    store = {"in": sym, "o": a, "n": 7}
    assert torch.equal(unpack(pack(store))["in"], sym)
    mirrored = symmetric(store)["o"]
    assert torch.equal(mirrored, a.triu() + a.triu(1).T) and store["n"] == 7


def silent_channel_problem():
    """Two input channels that the calibration data hardly used, one of them correlated with the
    strong ones: GPTQ moves rounding errors into it without a limit."""
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4096, 64, generator=g)
    x[:, 62] = 1e-4 * x[:, :8].sum(1)
    x[:, 63] = 1e-4 * torch.randn(4096, generator=g)
    h = Hessian(64)
    h.add(x)
    w = (torch.randn(64, 64, generator=g) * 0.05).to(torch.bfloat16).float()
    return w, gptq_prep(h.get(), True, 1e-9)


@pytest.mark.parametrize("fmt,method", [("bfp4", "exp"), ("bfp4", "gptq"), ("bfp8", "exp")])
def test_max_growth_bounds_silent_channels(fmt, method):
    w, prep = silent_channel_problem()
    with pytest.warns(UserWarning, match="max_growth"):
        free = round_proj(w, fmt, prep, method)
    assert growth(w, free).max() > 4
    q = round_proj(w, fmt, prep, method, max_growth=2)
    assert growth(w, q).max() <= 2 and on_grid(q, fmt)
    over = growth(w, free) > 2
    assert over.any() and not over.all()
    assert torch.equal(q[:, over], quantize(w, fmt)[:, over])
    assert torch.equal(q[:, ~over], free[:, ~over])


def test_max_growth_leaves_normal_exports_alone(recwarn):
    w, h = problem()
    prep = gptq_prep(h, True, 0.1)
    assert torch.equal(round_proj(w, "bfp4", prep), round_proj(w, "bfp4", prep, max_growth=2))
    assert not [r for r in recwarn if "max_growth" in str(r.message)]


def test_growth_of_a_zero_channel():
    w = torch.tensor([[0.0, 0.0, 1.0]] * 16)
    q = torch.tensor([[0.0, 0.01, 3.0]] * 16)
    assert growth(w, q).tolist() == [0.0, float("inf"), 3.0]


def test_max_growth_is_off_unless_a_config_sets_it():
    """Published packs stay reproducible: only the configs named here bound GPTQ, and without the
    setting round_proj returns GPTQ's own result, grown channels included."""
    from pathlib import Path

    from tensix_bfp.export import DEFAULTS, load_config

    configs = Path(__file__).resolve().parents[1] / "configs"
    bounded = {p.stem for p in configs.rglob("*.toml") if "max_growth" in load_config(p)["quant"]}
    assert bounded == {"qwen-agentworld-35b-a3b", "kat-coder-v2.5-dev"}
    assert "max_growth" not in DEFAULTS["quant"]
    w, prep = silent_channel_problem()
    with pytest.warns(UserWarning, match="max_growth"):
        assert torch.equal(round_proj(w, "bfp4", prep), gptq_search(w, prep))
        assert torch.equal(round_proj(w, "bfp8", prep), gptq(w, None, "bfp8", prep=prep)[0])
