"""The event loop: clients, the host process, SGLang's scheduler, the GPU.

What it copies from SGLang 297e54fd (file:line in research/2026-11-13/sched-map.md):

- Prefill first: any admissible prefill runs before decode
  (scheduler.py:3992-4005).
- Chunked prefill: one chunked request at a time, served first each pass with
  the whole chunk budget; others join only when budget is left
  (scheduler.py:4176-4184, schedule_policy.py:1140-1222, 1646-1676).
- Admission budget: --chunked-prefill-size and --max-prefill-tokens tokens a
  pass, at most max_running - running_bs requests, DFlash's min-free-slots
  delay (min_free_slots_delayer.py, scheduler.py:4104-4115).
- Mixed chunk (optional): decode rows ride in the prefill forward and commit one
  token each, no drafting (speculative_hook.py:1104, scheduler.py:4375-4410).
- Overlap loop: the next batch is chosen when the current one starts, so an
  arrival waits for the running forward and the one after it
  (scheduler.py:2061-2134).
- Memory: full-layer pool and SWA pool; running requests pin their KV;
  idle conversations are LRU-evictable and come back from the host copy
  (HiCache write-through) at a load-back cost.
- Host: one process tokenizes each turn's whole prompt, first come first
  served; while it tokenizes, output to every client waits (asyncio loop
  blocked).
"""

from __future__ import annotations

import bisect
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .params import Params
from .workload import ConvSpec, Load, build


def accept_alpha(mean: float, block: int) -> float:
    """Per-position accept probability giving `mean` tokens a step."""
    if mean <= 1.0:
        return 0.0
    if mean >= block:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        a = (lo + hi) / 2
        m = sum(a**j for j in range(block))
        if m < mean:
            lo = a
        else:
            hi = a
    return (lo + hi) / 2


def interp(table, x: float, log: bool = False) -> float:
    pts = sorted(table)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        # extend the last segment's slope
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        if log:
            return y1
        return y1 + (y1 - y0) / (x1 - x0) * (x - x1)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            if log:
                u = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            else:
                u = (x - x0) / (x1 - x0)
            return y0 + u * (y1 - y0)
    return pts[-1][1]


class Conv:
    def __init__(self, cid: int, spec: ConvSpec):
        self.cid = cid
        self.spec = spec
        self.turn = 0
        self.kv_total = 0  # tokens cached somewhere (device or host)
        self.kv_dev = 0  # tokens resident on the device
        self.swa_dev = 0  # SWA window tokens resident while idle
        self.locked = False
        self.last_use = 0.0


class Req:
    __slots__ = (
        "conv", "turn", "prompt", "out", "prefix", "computed", "out_done",
        "t_send", "t_arrive", "t_first_gen", "t_first", "t_final_gen", "t_final",
        "admitted", "swa_held", "order", "loaded", "computed_pending", "decoding",
    )

    def __init__(self, conv: Conv, turn: int, t_send: float, order: int):
        self.conv = conv
        self.turn = turn
        self.prompt = conv.spec.prompts[turn]
        self.out = conv.spec.out
        self.prefix = 0
        self.computed = 0
        self.out_done = 0
        self.t_send = t_send
        self.t_arrive = None
        self.t_first_gen = None
        self.t_first = None
        self.t_final_gen = None
        self.t_final = None
        self.admitted = False
        self.swa_held = 0
        self.order = order
        self.loaded = 0
        self.computed_pending = 0
        self.decoding = False


@dataclass
class Stats:
    busy: Dict[str, float] = field(default_factory=lambda: {
        "prefill_first": 0.0, "prefill_later": 0.0, "decode": 0.0, "mixed_decode_rows": 0.0})
    idle: float = 0.0
    n_prefill: int = 0
    n_decode: int = 0
    prefill_reqs_hist: Dict[int, int] = field(default_factory=dict)
    later_only_forwards: int = 0
    later_only_reqs: int = 0
    loaded_tokens: int = 0
    retracts: int = 0
    no_token_passes: int = 0
    decode_bs_sum: int = 0
    host_busy: float = 0.0


class Sim:
    def __init__(self, p: Params, load: Load):
        self.p = p
        self.load = load
        self.rng = random.Random(p.seed)
        self.alpha = accept_alpha(p.accept_mean, p.block)
        specs = build(load)
        self.convs = [Conv(i, s) for i, s in enumerate(specs)]
        self.by_slot: Dict[int, List[Conv]] = {}
        for c in self.convs:
            self.by_slot.setdefault(c.spec.slot, []).append(c)
        self.events: List[Tuple[float, int, str, object]] = []
        self.seq = 0
        self.host_free = 0.0
        self.client_free = 0.0  # client thread (client_gap): serial, one request's work at a time
        self.host_iv: List[Tuple[float, float]] = []
        self.host_starts: List[float] = []
        self.waiting: List[Req] = []
        self.running: List[Req] = []
        self.chunked: Optional[Req] = None
        self.done: List[Req] = []
        self.pdi_left = 0
        self.order = 0
        self.stats = Stats()
        self.t_end = 0.0

    # ---------------- events ----------------
    def push(self, t: float, kind: str, obj):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, obj))

    def send(self, conv: Conv, t: float):
        self.order += 1
        r = Req(conv, conv.turn, t, self.order)
        start = max(t, self.host_free)
        dur = self.p.host_fixed + self.p.host_per_tok * r.prompt
        end = start + dur
        self.host_free = end
        self.host_iv.append((start, end))
        self.host_starts.append(start)
        self.stats.host_busy += dur
        self.push(end, "arrive", r)

    def host_block_until(self, x: float) -> float:
        i = bisect.bisect_right(self.host_starts, x) - 1
        if i >= 0:
            s, e = self.host_iv[i]
            if s <= x < e:
                return e
        return x

    def advance(self, until: float):
        while self.events and self.events[0][0] <= until:
            t, _, kind, obj = heapq.heappop(self.events)
            self.handle(t, kind, obj)

    def handle(self, t: float, kind: str, obj):
        if kind == "start":
            self.send(obj, t)
        elif kind == "arrive":
            obj.t_arrive = t
            self.waiting.append(obj)
        elif kind in ("out_first", "out_final"):
            d = self.host_block_until(t)
            if d > t:
                self.push(d, kind, obj)  # loop busy: try again when it frees
                return
            r: Req = obj
            if kind == "out_first":
                r.t_first = t
            else:
                r.t_final = t
                self.done.append(r)
                self.t_end = max(self.t_end, t)
                self.next_turn(r.conv, t)

    def client_delay(self, t: float) -> float:
        """Time the next request leaves the client: think, plus (client_gap > 0) a serial client thread that
        spends client_gap seconds on each request (Nov 13 refit; 0 keeps the Nov 12 model)."""
        if self.p.client_gap <= 0:
            return t + self.p.think
        start = max(t, self.client_free)
        self.client_free = start + self.p.client_gap
        return self.client_free + self.p.think

    def next_turn(self, conv: Conv, t: float):
        conv.turn += 1
        if conv.turn < len(conv.spec.prompts):
            self.push(self.client_delay(t), "start", conv)
            return
        sl = self.by_slot[conv.spec.slot]
        i = sl.index(conv)
        if i + 1 < len(sl):
            self.push(self.client_delay(t), "start", sl[i + 1])

    # ---------------- memory ----------------
    def full_used(self) -> int:
        return sum(c.kv_dev for c in self.convs)

    def reserve(self) -> float:
        return sum((r.out - r.out_done) * self.p.reserve_ratio for r in self.running)

    def swa_used(self) -> int:
        cap = self.p.swa_window + 2 * self.p.block if self.p.swa_running_window else None
        held = [r.swa_held for r in self.running]
        if self.chunked is not None:
            held.append(self.chunked.swa_held)
        s = sum(min(h, cap) for h in held) if cap else sum(held)
        s += sum(c.swa_dev for c in self.convs if not c.locked)
        return s

    def evictable(self, exclude: Optional[Conv]) -> Tuple[int, int]:
        f = s = 0
        for c in self.convs:
            if not c.locked and c is not exclude:
                f += c.kv_dev
                s += c.swa_dev
        return f, s

    def evict(self, need_full: int, need_swa: int, exclude: Optional[Conv]):
        lru = sorted((c for c in self.convs if not c.locked and c is not exclude),
                     key=lambda c: c.last_use, reverse=(self.p.evict_order == "mru_idle"))
        for c in lru:
            if need_full <= 0:
                break
            x = min(c.kv_dev, need_full)
            c.kv_dev -= x
            need_full -= x
            if c.kv_dev < min(self.p.swa_window, c.kv_total):
                need_swa -= c.swa_dev
                c.swa_dev = 0
        for c in lru:
            if need_swa <= 0:
                break
            if c.swa_dev:
                need_swa -= c.swa_dev
                c.swa_dev = 0

    def make_room(self, alloc_full: int, alloc_swa: int, exclude: Optional[Conv]):
        free_f = self.p.kv_full - self.full_used()
        free_s = self.p.kv_swa - self.swa_used()
        self.evict(max(0, alloc_full - free_f), max(0, alloc_swa - free_s), exclude)

    # ---------------- admission ----------------
    def try_admit(self, r: Req, rem: int) -> Tuple[str, int]:
        """Returns (verdict, ext). verdict: ok | chunk | no_token."""
        c = r.conv
        p = self.p
        prefix = c.kv_total
        missing = prefix - c.kv_dev
        w = min(p.swa_window, prefix)
        swa_missing = max(0, w - c.swa_dev)
        ext_full = r.prompt - prefix
        ext = min(ext_full, rem)
        truncated = ext < ext_full
        need_full = missing + ext + 1 + (0 if truncated else r.out * p.reserve_ratio)
        need_swa = swa_missing + (min(ext, p.swa_window) if p.swa_running_window else ext)
        ev_f, ev_s = self.evictable(exclude=c)
        free_f = p.kv_full - self.full_used() - self.reserve()
        free_s = p.kv_swa - self.swa_used()
        if free_f + ev_f < need_full or free_s + ev_s < need_swa:
            return "no_token", 0
        # commit
        c.locked = True
        self.make_room(missing + ext, need_swa, exclude=c)
        c.kv_dev += missing + ext
        r.swa_held = c.swa_dev + swa_missing + ext
        c.swa_dev = 0
        r.prefix = prefix
        r.loaded = missing + swa_missing
        r.admitted = True
        return ("chunk" if truncated else "ok"), ext

    def try_continue(self, r: Req, rem: int) -> int:
        ext = min(r.prompt - r.computed_pending, rem)
        last = ext == r.prompt - r.computed_pending
        need_full = ext + (r.out * self.p.reserve_ratio if last else 0)
        ev_f, ev_s = self.evictable(exclude=r.conv)
        free_f = self.p.kv_full - self.full_used() - self.reserve()
        free_s = self.p.kv_swa - self.swa_used()
        need_s = min(ext, self.p.swa_window) if self.p.swa_running_window else ext
        if free_f + ev_f < need_full or free_s + ev_s < need_s:
            return 0
        self.make_room(ext, need_s, exclude=r.conv)
        r.conv.kv_dev += ext
        r.swa_held += ext
        return ext

    # ---------------- batch choice ----------------
    def order_waiting(self) -> List[Req]:
        w = list(self.waiting)
        pol = self.p.policy
        if pol == "lpm":
            w.sort(key=lambda r: (-r.conv.kv_total, r.order))
        elif pol == "spf":
            w.sort(key=lambda r: (max(1, r.prompt - r.conv.kv_total), r.order))
        else:
            w.sort(key=lambda r: r.order)
        return w

    def form_prefill(self, now: float = 0.0):
        p = self.p
        running_bs = len(self.running)
        # --prefill-decode-interval (scheduler.py:1400-1411): below min_bs the counter resets and prefill goes on;
        # otherwise one decode round passes. (SGLang also defers with an empty running batch at min_bs 0, and
        # spins idle rounds; here an empty batch never defers, since an idle round costs no GPU time.)
        if self.pdi_left > 0:
            if running_bs < self.p.prefill_decode_interval_min_bs:
                self.pdi_left = 0
            elif running_bs > 0:
                self.pdi_left -= 1
                return None
        if not self.waiting and self.chunked is None:
            return None
        allocatable = p.max_running - running_bs
        if (p.min_free_slots and self.chunked is None and running_bs > 0
                and allocatable < p.min_free_slots):
            return None
        if allocatable <= 0 and self.chunked is None:
            return None
        if (p.batch_wait > 0 and self.chunked is None and running_bs > 0 and self.waiting
                and all(r.conv.kv_total > 0 for r in self.waiting)
                and sum(r.prompt - r.conv.kv_total for r in self.waiting) < p.batch_min_tokens
                and now - min(r.t_arrive for r in self.waiting) < p.batch_wait):
            return None
        mixed_rows = running_bs if ((p.mixed_chunk or p.mixed_spec) and running_bs) else 0
        if p.mixed_spec:
            mixed_rows *= p.block
        rem = min(p.chunk, p.max_prefill_tokens) - mixed_rows
        items: List[Tuple[Req, int, int]] = []  # (req, ext, prefix_at_start)
        order = self.order_waiting()
        if self.chunked is not None:
            r = self.chunked
            limit = rem
            if p.policy == "spf" or p.chunk_reserve:
                remaining = r.prompt - r.computed_pending
                reserved = 0
                for q in order:
                    work = max(1, q.prompt - q.conv.kv_total)
                    if work >= remaining or reserved + work > rem - 1:
                        break
                    reserved += work
                if reserved:
                    limit = rem - reserved
            ext = self.try_continue(r, limit)
            if ext > 0:
                items.append((r, ext, r.computed_pending))
                r.computed_pending += ext
                rem -= ext
                if r.computed_pending >= r.prompt:
                    self.chunked = None
        for r in order:
            if rem <= 0:
                break
            if len(items) >= allocatable:
                break
            if r.prompt - r.conv.kv_total > rem and self.chunked is not None:
                break  # only one chunked request can be tracked
            verdict, ext = self.try_admit(r, rem)
            if verdict == "no_token":
                self.stats.no_token_passes += 1
                break
            r.computed_pending = r.prefix + ext
            items.append((r, ext, r.prefix))
            self.waiting.remove(r)
            rem -= ext
            if verdict == "chunk":
                self.chunked = r
                break
        if not items:
            return None
        return ("prefill", items, mixed_rows)

    def decide(self, now: float = 0.0):
        b = self.form_prefill(now)
        if b is not None:
            if self.p.prefill_decode_interval:
                self.pdi_left = self.p.prefill_decode_interval
            elif self.p.decode_between_chunks and self.chunked is not None:
                self.pdi_left = self.p.decode_between_chunks
            return b
        if self.running:
            return ("decode", list(self.running), 0)
        return None

    # ---------------- GPU time ----------------
    def bucket(self, n: int) -> int:
        bk = self.p.buckets
        if n > bk[-1]:
            return n
        i = bisect.bisect_left(bk, n)
        return bk[i]

    def prefill_time(self, items, mixed_rows: int) -> float:
        p = self.p
        n = sum(e for _, e, _ in items) + mixed_rows
        npad = self.bucket(n)
        f = interp(p.pf_tok_factor, n, log=True) if p.pf_tok_factor else 1.0
        attn = sum(e * (pre + e / 2) for _, e, pre in items)
        loaded = sum(r.loaded for r, _, pre in items if pre == r.prefix and r.loaded)
        nreq_rows = mixed_rows // p.block if p.mixed_spec else mixed_rows
        t = p.pf_fixed + p.pf_per_req * (len(items) + nreq_rows) + p.pf_tok * f * npad + p.pf_attn * attn
        if p.mixed_spec and mixed_rows:
            t += p.mixed_spec_extra * self.decode_time(nreq_rows)
        lb = 0.0
        if loaded:
            lb = p.lb_fixed + p.lb_per_tok * loaded
            t += lb
            self.stats.loaded_tokens += loaded
        if p.pf_small_model != "linear" and self.small_batch(items, mixed_rows, n):
            return self.small_time(items, t, lb, npad)
        t *= p.fwd_mult_small if n <= p.fwd_mult_threshold else p.fwd_mult_large
        return t

    def small_batch(self, items, mixed_rows: int, n: int) -> bool:
        """A batch of later-turn-sized requests: priced by the small-forward models."""
        return (mixed_rows == 0 and n <= self.p.pf_small_max and
                all(e <= self.p.fwd_mult_threshold for _, e, _ in items))

    def small_time(self, items, t_lin: float, lb: float, npad: int) -> float:
        """pf_small_model flat | lab | mid. t_lin: today's formula before the multiplier (with load-back)."""
        from . import smallfwd as SF
        p = self.p
        flat = t_lin * p.fwd_mult_small
        if p.pf_small_model == "flat":
            return flat
        ext = [e for _, e, _ in items]
        tl = SF.tiles(ext)
        pre = sum(max(1, -(-e // SF.TILE_TOKENS)) * pr for _, e, pr in items) / sum(
            max(1, -(-e // SF.TILE_TOKENS)) for e in ext)
        # reference: the lone 753-token turn at an 80K prefix, by today's formula, times the multiplier
        ref = (p.pf_fixed + p.pf_per_req + p.pf_tok * (interp(p.pf_tok_factor, SF.REF_TOKENS, log=True)
               if p.pf_tok_factor else 1.0) * self.bucket(SF.REF_TOKENS)
               + p.pf_attn * SF.REF_TOKENS * (SF.REF_PREFIX + SF.REF_TOKENS / 2)) * p.fwd_mult_small
        k = ref / SF.ref_lab_ms(self.bucket)
        lab = k * SF.lab_ms(npad, ext, pre) + p.pf_per_req * (len(items) - 1) * p.fwd_mult_small \
            + lb * p.fwd_mult_small
        if p.pf_small_model == "lab":
            return lab
        if p.pf_small_model == "mid":
            return 0.5 * (flat + lab)
        raise ValueError(p.pf_small_model)

    def decode_time(self, bs: int) -> float:
        return interp(self.p.dec_table, bs) * self.p.dec_scale

    def sample_accept(self, cap: int) -> int:
        k = 1
        while k < self.p.block and self.rng.random() < self.alpha:
            k += 1
        return min(k, cap)

    # ---------------- apply a batch ----------------
    def apply(self, batch, start: float) -> float:
        kind, items, mixed_rows = batch
        st = self.stats
        if kind == "prefill":
            dur = self.prefill_time(items, mixed_rows)
            end = start + dur
            st.n_prefill += 1
            st.prefill_reqs_hist[len(items)] = st.prefill_reqs_hist.get(len(items), 0) + 1
            tok_first = sum(e for r, e, _ in items if r.turn == 0)
            tok_all = sum(e for _, e, _ in items) + mixed_rows
            if tok_first == 0 and not mixed_rows:
                st.later_only_forwards += 1
                st.later_only_reqs += len(items)
            st.busy["prefill_first"] += dur * tok_first / tok_all
            st.busy["prefill_later"] += dur * (tok_all - tok_first - mixed_rows) / tok_all
            st.busy["mixed_decode_rows"] += dur * mixed_rows / tok_all
            if mixed_rows:
                for r in list(self.running):
                    k = self.sample_accept(r.out - r.out_done) if self.p.mixed_spec else 1
                    self.commit(r, k, end)
            for r, e, pre in items:
                r.computed = pre + e
                r.conv.kv_total = max(r.conv.kv_total, r.computed)
                r.conv.last_use = end
                if r.computed >= r.prompt and not r.decoding:
                    r.decoding = True
                    if r.t_first_gen is None:
                        r.t_first_gen = end
                        r.out_done = 1
                        self.push(end + self.p.out_lat, "out_first", r)
                    if r.out_done >= r.out:
                        self.finish(r, end)
                    else:
                        self.running.append(r)
            return end
        bs = len(items)
        dur = self.decode_time(bs)
        end = start + dur
        st.n_decode += 1
        st.decode_bs_sum += bs
        st.busy["decode"] += dur
        for r in items:
            k = self.sample_accept(r.out - r.out_done)
            self.commit(r, k, end)
        self.check_decode_mem(end)
        return end

    def commit(self, r: Req, k: int, end: float):
        r.out_done += k
        r.conv.kv_dev += k
        r.conv.kv_total += k
        r.swa_held += k
        r.conv.last_use = end
        if r.out_done >= r.out:
            self.running.remove(r)
            self.finish(r, end)

    def finish(self, r: Req, end: float):
        c = r.conv
        r.t_final_gen = end
        c.locked = False
        c.kv_dev = min(c.kv_dev, c.kv_total)
        c.swa_dev = min(self.p.swa_window, c.kv_dev)
        c.last_use = end
        r.swa_held = 0
        self.push(end + self.p.out_lat, "out_final", r)

    def check_decode_mem(self, now: float):
        over = self.full_used() - self.p.kv_full
        if over > 0:
            self.evict(over, 0, exclude=None)
        over = self.full_used() - self.p.kv_full
        while over > 0 and len(self.running) > 1:
            # retract the newest request: its KV stays cached, it re-queues
            r = max(self.running, key=lambda q: q.order)
            self.running.remove(r)
            self.stats.retracts += 1
            c = r.conv
            c.locked = False
            c.kv_total = c.kv_dev  # what it has computed stays cached
            c.swa_dev = min(self.p.swa_window, c.kv_dev)
            r.swa_held = 0
            r.decoding = False
            r.admitted = False
            r.prompt = c.kv_total + 1  # recompute one token, then decode resumes
            self.evict(over, 0, exclude=None)
            self.waiting.insert(0, r)
            over = self.full_used() - self.p.kv_full

    # ---------------- main loop ----------------
    def run(self, max_time: float = 1e6):
        for sl, convs in sorted(self.by_slot.items()):
            self.push(sl * self.load.stagger, "start", convs[0])
        t_gpu = 0.0
        last_start = None
        n_req_total = sum(len(c.spec.prompts) for c in self.convs)
        while len(self.done) < n_req_total:
            vis = last_start if (self.p.overlap and last_start is not None) else t_gpu
            self.advance(vis)
            batch = self.decide(vis)
            if batch is None and vis < t_gpu:
                self.advance(t_gpu)
                batch = self.decide(t_gpu)
            if batch is None:
                if not self.events:
                    raise RuntimeError("stuck: no work and no events")
                nt = self.events[0][0]
                if nt > t_gpu:
                    self.stats.idle += nt - t_gpu
                    t_gpu = nt
                self.advance(t_gpu)
                last_start = None
                continue
            end = self.apply(batch, t_gpu)
            last_start = t_gpu
            t_gpu = end
            if t_gpu > max_time:
                raise RuntimeError("time limit")
        # drain output events
        self.advance(float("inf"))
        return self


