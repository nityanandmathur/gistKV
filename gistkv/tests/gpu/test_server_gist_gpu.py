"""Server gist on the real flash-attn paged path (GPU). Gate for experiment E6."""
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_paged_decode_with_gist_equals_reference():
    from gistkv.src.cache.gist_state import GistState
    from nanovllm_voxcpm.engine.gist_pool import GistPool
    from nanovllm_voxcpm.layers.attention import Attention
    from nanovllm_voxcpm.utils.context import reset_all_contexts, set_context

    torch.manual_seed(0)
    hq, hkv, d, bs, nb = 16, 2, 128, 256, 16
    dt, dev = torch.bfloat16, "cuda"
    attn = Attention(hq, d, d ** -0.5, hkv, is_causal=True)
    attn.k_cache = (torch.randn(nb, bs, hkv, d, device=dev) * 0.5).to(dt)
    attn.v_cache = torch.randn(nb, bs, hkv, d, device=dev).to(dt)
    # 6 logical blocks on physical [3, 9, 1, 12, 7, 4]; the new token sits at offset 9 of logical block 5.
    evicted = [9, 1, 12]                            # sink_blocks=1, window_blocks=2 -> logical 1..3 evicted
    kept = [3, 7, 4]
    gate = (torch.randn(hq, d, device=dev) * 0.5).to(dt)
    pool = GistPool([attn], [gate], n_slots=2, device=dev)
    pool.fold([1] * len(evicted), evicted)

    q = torch.randn(1, hq, d, device=dev).to(dt)
    k = torch.randn(1, hkv, d, device=dev).to(dt)
    v = torch.randn(1, hkv, d, device=dev).to(dt)
    off = 9

    def run(slot):
        set_context(False, slot_mapping=torch.tensor([kept[-1] * bs + off], dtype=torch.int32, device=dev),
                    context_lens=torch.tensor([(len(kept) - 1) * bs + off + 1], dtype=torch.int32, device=dev),
                    block_tables=torch.tensor([kept], dtype=torch.int32, device=dev),
                    gist_slots=torch.tensor([slot], dtype=torch.int64, device=dev))
        try:
            return attn(q, k, v).float()
        finally:
            reset_all_contexts()

    with torch.no_grad():
        o_gist, o_plain = run(1), run(pool.dummy)
        keys = torch.cat([attn.k_cache[3], attn.k_cache[7], attn.k_cache[4][:off + 1]]).float()
        vals = torch.cat([attn.v_cache[3], attn.v_cache[7], attn.v_cache[4][:off + 1]]).float()
        ref = F.scaled_dot_product_attention(q.float().view(1, hq, 1, d), keys.permute(1, 0, 2)[None],
                                             vals.permute(1, 0, 2)[None], enable_gqa=True)
        gs = GistState(gate.float(), hkv, hq, d)
        for b in evicted:
            for t in range(bs):
                gs.fold(attn.k_cache[b, t].float().view(1, hkv, 1, d), attn.v_cache[b, t].float().view(1, hkv, 1, d), 0)
        ref_gist = gs.blend(ref, q.float().view(1, hq, 1, d))
    assert torch.allclose(o_plain.view(1, hq, d), ref.view(1, hq, d), atol=3e-2)
    assert torch.allclose(o_gist.view(1, hq, d), ref_gist.view(1, hq, d), atol=3e-2)
    assert (o_gist - o_plain).abs().max() > 1e-2       # the gist really contributes


def test_server_end_to_end_with_gist_and_reservation(tmp_path, monkeypatch, v2_path):
    """Real VoxCPM2 server, W256 bounded + random-gate gist + reservation: long enough to
    evict, audio is finite, no preemption."""
    n_layers = 28 + 8
    ck = tmp_path / "gate.pt"
    torch.save({"gate": [torch.randn(1, 16, 128) * 0.01 for _ in range(n_layers)],
                "meta": {"window": 256, "block_size": 256, "mode": "linear"}}, ck)
    monkeypatch.setenv("GISTKV_WINDOW", "256")
    monkeypatch.setenv("GISTKV_GIST_CKPT", str(ck))
    monkeypatch.setenv("GISTKV_RESERVE", "1")
    from nanovllm_voxcpm import VoxCPM
    text = json.loads((ROOT / "gistkv/data/long_set.jsonl").read_text().splitlines()[0])["text"]
    server = VoxCPM.from_pretrained("openbmb/VoxCPM2", max_num_batched_tokens=16384, max_num_seqs=4,
                                    max_model_len=4096, gpu_memory_utilization=0.5, devices=[0])
    sr = int(server.get_model_info()["sample_rate"])
    chunks = list(server.generate(target_text=text, cfg_value=2.0, max_generate_length=900))
    wav = np.concatenate(chunks).astype(np.float32).reshape(-1)
    assert np.isfinite(wav).all()
    assert wav.size / sr > 0.16 * 600                 # > 600 patches -> at least one block evicted
