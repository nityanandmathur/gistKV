"""Server gist (nanovllm) without a GPU: the pool math must equal the reference decode
gist, and the real Scheduler/BlockManager must hand every evicted block to the fold
exactly once, recycle gist slots, and (with GISTKV_RESERVE=1) never preempt."""
import math
import types
from collections import defaultdict

import pytest
import torch

from gistkv.src.cache.gist_state import GistState
from nanovllm_voxcpm.engine.gist_pool import GistPool, fold_blocks, gist_read
from nanovllm_voxcpm.engine.scheduler import Scheduler
from nanovllm_voxcpm.engine.sequence import Sequence


def test_fold_and_read_equal_reference_gist_state():
    torch.manual_seed(0)
    hq, hkv, d, bs, nb = 4, 2, 8, 4, 3
    k = torch.randn(nb, bs, hkv, d)
    v = torch.randn(nb, bs, hkv, d)
    gate = torch.randn(hq, d)
    ref = GistState(gate, hkv, hq, d)
    for b in range(nb):                       # token by token, as the plain decode path folds
        for t in range(bs):
            ref.fold(k[b, t].view(1, hkv, 1, d), v[b, t].view(1, hkv, 1, d), window=0)
    dS, dz = fold_blocks(k, v)
    S, z = dS.sum(0, keepdim=True), dz.sum(0, keepdim=True)
    assert torch.allclose(S, ref.S, atol=1e-4) and torch.allclose(z, ref.z, atol=1e-4)
    q = torch.randn(1, hq, d)
    got = gist_read(q, S, z, gate)
    want = ref.blend(torch.zeros(1, hq, 1, d), q.view(1, hq, 1, d)).view(1, hq, d)
    assert torch.allclose(got, want, atol=1e-4)


def _fake_attn(hq=4, hkv=2, d=8, blocks=10, bs=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return types.SimpleNamespace(num_heads=hq, num_kv_heads=hkv, head_dim=d,
                                 k_cache=torch.randn(blocks, bs, hkv, d, generator=g),
                                 v_cache=torch.randn(blocks, bs, hkv, d, generator=g))


def test_pool_folds_per_slot_and_dummy_stays_zero():
    layers = [_fake_attn(seed=0), _fake_attn(seed=1)]
    gates = [torch.randn(1, 4, 8), torch.randn(1, 4, 8)]
    pool = GistPool(layers, gates, n_slots=3, device="cpu")
    pool.fold([0, 2, 0], [5, 1, 7])           # slot 0 gets blocks 5 and 7, slot 2 gets block 1
    for li, attn in enumerate(layers):
        dS, dz = fold_blocks(attn.k_cache[[5, 7]], attn.v_cache[[5, 7]])
        assert torch.allclose(pool.S[li][0], dS.sum(0), atol=1e-5)
        assert torch.allclose(pool.z[li][2], fold_blocks(attn.k_cache[[1]], attn.v_cache[[1]])[1][0], atol=1e-5)
        assert pool.S[li][1].abs().sum() == 0 and pool.S[li][pool.dummy].abs().sum() == 0
    q = torch.randn(3, 4, 8)
    out = pool.read(0, q, torch.tensor([0, pool.dummy, 2]))
    assert out[1].abs().sum() == 0            # dummy / empty slot contributes nothing
    pool.reset([0])
    assert pool.S[0][0].abs().sum() == 0 and pool.S[0][2].abs().sum() > 0
    assert pool.bytes_per_slot() == 2 * 4 * (2 * 8 * 8 + 2 * 8)
    with pytest.raises(ValueError):
        GistPool(layers, gates[:1], n_slots=1, device="cpu")


def _sched(monkeypatch, blocks, bs=4, max_num_seqs=8, gist=True, reserve=False, slots=None):
    monkeypatch.setenv("GISTKV_GIST_CKPT", "x.pt") if gist else monkeypatch.delenv("GISTKV_GIST_CKPT", raising=False)
    monkeypatch.setenv("GISTKV_RESERVE", "1" if reserve else "0")
    if slots is not None:
        monkeypatch.setenv("GISTKV_GIST_SLOTS", str(slots))
    cfg = types.SimpleNamespace(max_num_seqs=max_num_seqs, max_num_batched_tokens=10_000,
                                num_kvcache_blocks=blocks, kvcache_block_size=bs)
    return Scheduler(cfg)


def _seq(i, prompt, bs, window, gen, windowed=True):
    s = Sequence(f"s{i}", list(range(1000 * i, 1000 * i + prompt)), bs)
    if windowed:
        s.sink_blocks, s.window_blocks = math.ceil(prompt / bs), math.ceil(window / bs)
        s.gist_eligible = True
    total = math.ceil((prompt + gen) / bs)
    s.max_blocks = min(total, s.sink_blocks + s.window_blocks + 1) if windowed else total
    s.target = prompt + gen
    return s


def _drive(sched, seqs, max_steps=5000):
    """Engine loop: schedule, (fake) run, append one token, finish at target length."""
    for s in seqs:
        sched.add(s)
    folded, steps = defaultdict(list), 0
    while not sched.is_finished() and steps < max_steps:
        batch, is_prefill = sched.schedule()
        for s in batch:
            folded[s.seq_id] += s.gist_pending        # what preprocess_seq hands the runner
            s.gist_pending = []
            s.append_token(b"x")
            if len(s) >= s.target:
                s.stoped = True
        for s in batch:
            if s.stoped:
                sched.finish(s)
        steps += 1
    assert sched.is_finished(), "workload did not drain"
    return folded


def test_every_evicted_block_is_folded_once_and_slots_recycle(monkeypatch):
    bs = 4
    sched = _sched(monkeypatch, blocks=64, bs=bs, slots=2)
    seqs = [_seq(i, prompt=6, bs=bs, window=8, gen=40) for i in range(5)]
    folded = _drive(sched, seqs)
    for s in seqs:
        # blocks after the sink that left the table: (all blocks) - sink - window kept at the end
        n_blocks = math.ceil(s.target / bs)
        assert len(folded[s.seq_id]) == n_blocks - s.sink_blocks - s.window_blocks
        assert s.gist_slot == -1                      # released at finish
    assert sorted(sched._free_gist_slots) == [0, 1]   # only 2 slots, yet 5 streams completed


def test_no_gist_slot_means_no_admission(monkeypatch):
    sched = _sched(monkeypatch, blocks=64, slots=1)
    a, b = _seq(0, 6, 4, 8, 40), _seq(1, 6, 4, 8, 40)
    sched.add(a)
    sched.add(b)
    batch, is_prefill = sched.schedule()
    assert is_prefill and [s.seq_id for s in batch] == ["s0"] and b.gist_slot == -1


def test_full_attention_streams_get_no_gist_slot(monkeypatch):
    sched = _sched(monkeypatch, blocks=64)
    s = _seq(0, 6, 4, 8, 10, windowed=False)
    _drive(sched, [s])
    assert s.gist_slot == -1


def _pressure_workload(bs=4):
    # 6 full-attention streams that each grow to 13 blocks in a 40-block pool
    return [_seq(i, prompt=6, bs=bs, window=0, gen=44, windowed=False) for i in range(6)]


def test_reservation_prevents_preemption_under_pressure(monkeypatch):
    greedy = _sched(monkeypatch, blocks=40, gist=False, reserve=False)
    _drive(greedy, _pressure_workload())
    reserved = _sched(monkeypatch, blocks=40, gist=False, reserve=True)
    _drive(reserved, _pressure_workload())
    assert greedy.num_preemptions > 0            # the failure mode the reservation removes
    assert reserved.num_preemptions == 0


def test_reservation_admits_bounded_streams_tightly(monkeypatch):
    """Bounded streams reserve only sink + window + 1 blocks, so many fit at once."""
    sched = _sched(monkeypatch, blocks=40, gist=False, reserve=True)
    seqs = [_seq(i, prompt=6, bs=4, window=8, gen=200) for i in range(9)]
    for s in seqs:
        sched.add(s)
    batch, is_prefill = sched.schedule()
    # each reserves min(total, 2 + 2 + 1) = 5 blocks -> 8 of 9 fit in 40 blocks
    assert is_prefill and len(batch) == 8
    _drive(sched, [])
    assert sched.num_preemptions == 0
