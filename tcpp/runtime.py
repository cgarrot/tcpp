"""TCPP runtime — exact out-of-core inference for large dense LLMs.

Streams a BF16 checkpoint layer-by-layer from disk through a small GPU,
producing argmax outputs BIT-EXACT with an in-VRAM eager forward.

Validated on Qwen3.8-27B (52GB BF16, 64 layers) on an 8GB RTX 3070:
  - bit-exact query-chunked attention vs eager (K=2048/4096, hash-level)
  - inter-process determinism (3 fresh processes, all SHA256 identical)
  - K=2048: 33s | K=4096: 38s | K=8192: 47.5s (172 positions/s)

Faithful port of the experimentally validated pipeline (68_tier_v3 +
query-chunked exact attention). Do not "simplify" the synchronization:
every semaphore and event is a race guard.
"""
import json, os, glob, struct, sys, time, threading, re
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PREADV_MAX = 1 << 30  # iovec cap (~1GB)
ATTENTION_LAYERS_EVERY = 4  # qwen3_5 hybrid: attention at i % 4 == 3


def build_page_index(model_dir):
    """Zero-copy page index over the original safetensors shards."""
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    assert shards, f"no safetensors in {model_dir}"
    param_meta = defaultdict(list)
    specials = {}
    for f in shards:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        base = 8 + n
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            off = base + meta["data_offsets"][0]
            m = re.search(r"layers\.(\d+)\.", name)
            if m and name.startswith("model.language_model.layers."):
                l = int(m.group(1))
                pname = name.split(".layers.%d." % l)[1]
                param_meta[l].append((pname, f, off, meta["dtype"], tuple(meta["shape"])))
            else:
                short = name.replace("model.language_model.", "")
                if not short.startswith("visual"):
                    specials[short] = (f, off, meta["data_offsets"][1] - meta["data_offsets"][0],
                                       meta["dtype"], tuple(meta["shape"]))
    pages = {}
    for l in sorted(param_meta):
        by_file = {}
        for pn, f, off, dt, shp in param_meta[l]:
            by_file.setdefault(f, []).append((off, pn, dt, shp))
        table = []; segs = []; acc = 0
        for f in sorted(by_file):
            for off, pn, dt, shp in sorted(by_file[f]):
                nb = int(np.prod(shp)) * 2  # BF16
                if segs and segs[-1][0] == f and segs[-1][2] == off:
                    segs[-1][2] = off + nb
                else:
                    segs.append([f, off, off + nb])
                table.append((pn, acc, dt, shp)); acc += nb
        pages[l] = dict(regions=[(f, s, e) for f, s, e in segs], nbytes=acc, params=table)
    return pages, specials


def chunked_exact_attention(module, query, key, value, attention_mask, scaling,
                            dropout=0.0, qchunk=1024, **kwargs):
    """Bit-exact replication of HF eager_attention_forward, query-chunked.

    Same op order (matmul -> *scaling -> +mask -> softmax fp32 -> cast bf16
    -> matmul), same transpose; only the query axis is chunked so the full
    [T, T] matrix is never materialized. Demonstrated hash-identical to eager
    at K=2048/4096 for QCHUNK in {512, 1024, 2048}.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    key_states = M.repeat_kv(key, module.num_key_value_groups)
    value_states = M.repeat_kv(value, module.num_key_value_groups)
    T = query.shape[2]
    parts = []
    for qs in range(0, T, qchunk):
        qe = min(qs + qchunk, T)
        attn_weights = torch.matmul(query[:, :, qs:qe], key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask[:, :, qs:qe, :]
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        parts.append(torch.matmul(attn_weights, value_states))
    attn_output = torch.cat(parts, dim=2).transpose(1, 2).contiguous()
    return attn_output, None


def memavail_gb():
    with open("/proc/meminfo") as f:
        for l in f:
            if l.startswith("MemAvailable"):
                return int(l.split()[1]) / 2**20
    return 0


def read_into(fds, f, s, e, dest_u8, pos):
    """preadv directly into dest (numpy uint8) at pos."""
    fd = fds.get(f)
    if fd is None:
        fd = os.open(f, os.O_RDONLY); fds[f] = fd
    remaining = e - s; off = s
    while remaining > 0:
        want = min(PREADV_MAX, remaining)
        mv = memoryview(dest_u8[pos:pos + want])
        got = os.preadv(fd, [mv], off)
        if not got:
            raise IOError("preadv vide")
        pos += got; off += got; remaining -= got
    try:
        os.posix_fadvise(fd, s, e - s, os.POSIX_FADV_DONTNEED)
    except Exception:
        pass


class TcppRuntime:
    def __init__(self, model_dir, resident=None, margin_gb=2.0, ring_n=2,
                 qchunk=1024, drop_caches=True, verbose=True):
        self.model_dir = model_dir
        self.DEV = "cuda"
        self.RING_N = ring_n
        self.QCHUNK = qchunk
        self.verbose = verbose

        self.PAGES, self.SPECIALS = build_page_index(model_dir)
        self.L = len(self.PAGES)

        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        self.M = M
        cfg = AutoConfig.from_pretrained(model_dir)
        self.tc = cfg.text_config

        # bit-exact chunked attention (installed BEFORE layer construction)
        M.eager_attention_forward = self._make_attention()

        _prev = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                self.LAYERS = [M.Qwen3_5DecoderLayer(self.tc, layer_idx=l) for l in range(self.L)]
        finally:
            torch.set_default_dtype(_prev)
        for lyr in self.LAYERS:
            lyr.eval()
        self.tok = AutoTokenizer.from_pretrained(model_dir)

        # RAM budget -> auto-resident layers
        if drop_caches:
            os.system("sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null")
            time.sleep(1)
        avail = memavail_gb()
        _lm_gb = self.SPECIALS["lm_head.weight"][2] / 2**30
        _ring_gb = ring_n * (max(p["nbytes"] for p in self.PAGES.values()) / 2**30)
        budget = min(21.0, avail - _lm_gb - _ring_gb - 1.0 - margin_gb)
        per_layer = max(p["nbytes"] for p in self.PAGES.values()) / 2**30
        self.RESIDENT = min(resident if resident else self.L,
                            max(1, int(budget / per_layer))) if resident else \
            min(self.L, max(1, int(budget / per_layer)))
        if resident:
            self.RESIDENT = min(resident, self.L)
        if self.verbose:
            print(f"[tcpp] avail {avail:.1f} GiB | resident {self.RESIDENT}/{self.L} couches "
                  f"| ring {ring_n}x{per_layer:.2f}GiB | QCHUNK={qchunk}")
        self.COLD = list(range(self.RESIDENT, self.L))

        # lm_head hot in anonymous RAM
        f, off, nb, dt, shp = self.SPECIALS["lm_head.weight"]
        self.LM_W = torch.empty(shp, dtype=torch.bfloat16)
        with open(f, "rb") as fh:
            fh.seek(off)
            raw = fh.read(nb)
        self.LM_W.view(-1).view(torch.uint8).numpy()[:] = np.frombuffer(raw, dtype=np.uint8)
        del raw
        if self.verbose:
            print(f"[tcpp] lm_head RAM: {nb/2**30:.2f} GiB")

        # resident layers in normal RAM
        self.FDS = {}
        self.resident = {}
        tot = 0
        for i in range(self.RESIDENT):
            t8 = torch.empty(self.PAGES[i]["nbytes"], dtype=torch.uint8)
            pos = 0
            for (ff, s, e) in self.PAGES[i]["regions"]:
                read_into(self.FDS, ff, s, e, t8.numpy(), pos); pos += e - s
            self.resident[i] = t8; tot += self.PAGES[i]["nbytes"]
        if self.verbose:
            print(f"[tcpp] resident RAM: {self.RESIDENT} couches, {tot/2**30:.1f} GiB")

        gpu_big = max(self.PAGES[l]["nbytes"] for l in self.COLD) if self.COLD else \
            max(p["nbytes"] for p in self.PAGES.values())
        self.ring = [torch.empty(gpu_big, dtype=torch.uint8, pin_memory=True) for _ in range(ring_n)]
        self.GPU_PAGES = [torch.empty(gpu_big, dtype=torch.uint8, device=self.DEV) for _ in range(ring_n)]
        self.GPU_BF16 = [g.view(torch.bfloat16) for g in self.GPU_PAGES]
        self.copy_stream = torch.cuda.Stream()

        _prev = torch.get_default_dtype(); torch.set_default_dtype(torch.float32)
        try:
            self.ROT = M.Qwen3_5TextRotaryEmbedding(self.tc)
        finally:
            torch.set_default_dtype(_prev)

    def _make_attention(self):
        qchunk = self.QCHUNK
        def _attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
            return chunked_exact_attention(module, query, key, value, attention_mask,
                                           scaling, dropout, qchunk, **kw)
        return _attn

    def bind_layer(self, l, gpu_page):
        lyr = self.LAYERS[l]
        table = {pn: (off, shp) for pn, off, dt, shp in self.PAGES[l]["params"]}
        for mn, mod in lyr.named_modules():
            for pn in list(mod._parameters.keys()):
                full = f"{mn}.{pn}" if mn else pn
                if full in table:
                    off, shp = table[full]
                    mod._parameters[pn] = torch.nn.Parameter(
                        gpu_page[off // 2: off // 2 + int(np.prod(shp))].view(*shp),
                        requires_grad=False)
            for bn in list(mod._buffers.keys()):
                full = f"{mn}.{bn}" if mn else bn
                if full in table:
                    off, shp = table[full]
                    mod._buffers[bn] = gpu_page[off // 2: off // 2 + int(np.prod(shp))].view(*shp)
        return lyr

    @torch.no_grad()
    def pipelined_pass(self, ids):
        """Full forward. Returns (argmax per position [T], stats)."""
        T0 = time.perf_counter()
        K = len(ids)
        f, off, nb, dt, shp = self.SPECIALS["embed_tokens.weight"]
        mm = np.memmap(f, dtype=np.uint8, mode="r")
        emb_w = torch.frombuffer(memoryview(mm[off:off + nb]), dtype=torch.bfloat16).view(*shp)
        h = emb_w[torch.tensor(ids)].unsqueeze(0).to(self.DEV, torch.bfloat16)

        cos, sin = self.ROT(torch.empty(1, K, self.tc.hidden_size, dtype=torch.bfloat16),
                            torch.arange(K).unsqueeze(0))
        pe = (cos.to(self.DEV), sin.to(self.DEV))
        if K <= 8192:
            causal = torch.triu(torch.full((1, 1, K, K), float("-inf"), device=self.DEV), 1).to(torch.bfloat16)
        else:
            causal = torch.full((1, 1, K, K), float("-inf"), dtype=torch.bfloat16, device=self.DEV).triu_(1)
        pos_ids = torch.arange(K, device=self.DEV)

        ssd_done = threading.Event()
        ready = [threading.Semaphore(0) for _ in range(self.RING_N)]
        free = [threading.Semaphore(1) for _ in range(self.RING_N)]
        def ssd_loop():
            j = 0
            for l in self.COLD:
                free[j].acquire()
                pos = 0
                for (ff, s, e) in self.PAGES[l]["regions"]:
                    read_into(self.FDS, ff, s, e, self.ring[j].numpy(), pos); pos += e - s
                ready[j].release()
                j = (j + 1) % self.RING_N
            ssd_done.set()
        threading.Thread(target=ssd_loop, daemon=True).start()

        gpu_ready = [threading.Semaphore(0) for _ in range(self.L)]
        evs = [torch.cuda.Event() for _ in range(self.L)]
        comp_evs = [torch.cuda.Event() for _ in range(self.L)]
        comp_done = [threading.Semaphore(0) for _ in range(self.L)]

        def h2d_loop():
            for i in range(self.L):
                g = i % self.RING_N
                nbp = self.PAGES[i]["nbytes"]
                # RACE GUARD: buffer g was used by layer i-RING_N's compute.
                if i >= self.RING_N:
                    comp_done[i - self.RING_N].acquire()
                    self.copy_stream.wait_event(comp_evs[i - self.RING_N])
                if i < self.RESIDENT:
                    src = self.resident[i]
                else:
                    j = (i - self.RESIDENT) % self.RING_N
                    ready[j].acquire()
                    src = self.ring[j]
                with torch.cuda.stream(self.copy_stream):
                    self.GPU_PAGES[g][:nbp].copy_(src[:nbp], non_blocking=True)
                evs[i].record(self.copy_stream)
                gpu_ready[i].release()
                if i >= self.RESIDENT:
                    while not evs[i].query():
                        time.sleep(0.0005)
                    free[j].release()
        threading.Thread(target=h2d_loop, daemon=True).start()

        cur = 0
        for i in range(self.L):
            gpu_ready[i].acquire()
            torch.cuda.current_stream().wait_event(evs[i])
            lyr = self.bind_layer(i, self.GPU_BF16[cur])
            h = lyr(h, position_embeddings=pe,
                    attention_mask=(causal if i % ATTENTION_LAYERS_EVERY == 3 else None),
                    position_ids=pos_ids, past_key_values=None, use_cache=False)
            comp_evs[i].record()
            comp_done[i].release()
            cur = 1 - cur
        ssd_done.wait(timeout=30)

        f, off, nb, dt, shp = self.SPECIALS["norm.weight"]
        nrm = torch.frombuffer(memoryview(np.memmap(f, dtype=np.uint8, mode="r")[off:off + nb]),
                               dtype=torch.bfloat16).view(*shp).to(self.DEV)
        x = h.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        Hf = (x * (1.0 + nrm.float()))[0]          # Qwen norm: (1 + w)
        best_val = None; best_idx = None
        CH = 100000; PSTEP = 384
        for p0 in range(0, Hf.shape[0], PSTEP):
            hp = Hf[p0:p0 + PSTEP]
            bv = bi = None
            for j0 in range(0, self.LM_W.shape[0], CH):
                Wg = self.LM_W[j0:j0 + CH].to(self.DEV, non_blocking=True)
                lg = (hp.to(torch.bfloat16) @ Wg.t()).float()
                v, idx = lg.max(-1); idx = idx + j0
                if bv is None:
                    bv, bi = v, idx
                else:
                    m = v > bv; bv[m] = v[m]; bi[m] = idx[m]
                del Wg, lg, v, idx
            if best_val is None:
                best_val, best_idx = bv, bi
            else:
                best_val = torch.cat([best_val, bv]); best_idx = torch.cat([best_idx, bi])
        wall = time.perf_counter() - T0
        return best_idx.cpu(), dict(wall_s=round(wall, 2), K=K,
                                    pos_s=round(K / wall, 1), resident=self.RESIDENT)

    @torch.no_grad()
    def generate(self, prompt_ids, max_new=16, echo=True):
        """Greedy generation. Each token costs one full layer sweep (~30s on
        NVMe). Returns (all_ids, n_new)."""
        ids = list(prompt_ids)
        for step in range(max_new):
            t0 = time.perf_counter()
            am, st = self.pipelined_pass(ids)
            nxt = am[-1].item()
            ids.append(nxt)
            if echo:
                dt = time.perf_counter() - t0
                print(f"[tcpp] tok {step+1}/{max_new} ({dt:.1f}s): "
                      f"{self.tok.decode([nxt])!r}", flush=True)
        return ids, max_new
