"""Own check: the load client. Python standard library only (asyncio streams, a small HTTP/1.1 client).

It posts SGLang's native /generate the way SGLang's own benchmark does (python/sglang/benchmark/serving.py, async_request_sglang_generate):
{"input_ids": [...] | "text": "...", "sampling_params": {"temperature": 0, "max_new_tokens": 220, "ignore_eos": true}, "stream": true}.

One slot is one coroutine. A slot runs its conversations back to back; a conversation runs its turns back to back, each turn sent as soon
as the reply to the one before has ended. Turn 0 is the trace's first prompt. Turn k is the turn k-1 prompt, then the 220 ids the model
returned, then the trace's piece k-1 (753 ids). With a server that caches prefixes the cache hit is about 0.92.
A conversation marked "varied" (make_var_trace.py) is sent whole: its first prompt and its pieces at their own lengths.

No aiohttp: the image has it, this box does not, and the tests must run here. The client opens one connection a request.
"""
import asyncio
import json
import os
import time

HOST = "127.0.0.1"


def body_extra(spec=None):
    """Lab only: extra top-level /generate fields from OCLOAD_BODY_EXTRA, written k=v,k=v with JSON values
    (return_logprob=true,top_logprobs_num=20). Returns the bytes to put before the body's closing brace ("" when unset)."""
    spec = os.environ.get("OCLOAD_BODY_EXTRA", "") if spec is None else spec
    if not spec.strip():
        return b""
    obj = {}
    for pair in spec.split(","):
        k, sep, v = pair.partition("=")
        if not sep or not k.strip():
            raise ValueError("OCLOAD_BODY_EXTRA wants k=v,k=v: %r" % spec)
        obj[k.strip()] = json.loads(v)
    for k in obj:
        if k in ("input_ids", "text", "sampling_params", "stream"):
            raise ValueError("OCLOAD_BODY_EXTRA may not replace %s" % k)
    return b"," + json.dumps(obj, separators=(",", ":")).encode()[1:-1]


class Prompt:
    """One conversation's growing prompt, kept as a ready JSON fragment so that a 90,000-id prompt is never serialised again."""

    def __init__(self, conv, mode, first_turn, new_per_turn):
        self.mode, self.new = mode, new_per_turn
        self.conv = conv
        if mode == "ids":
            self.ids = list(conv["first"] if conv.get("varied") else conv["first"][:first_turn])
            self.frag = bytearray(",".join(map(str, self.ids)).encode())
            self.text = None
        elif mode == "text":
            self.ids = []
            self.text = conv["first_text"]
            self.frag = None
        else:
            raise ValueError("body is ids or text")

    def sent_tokens(self):
        return len(self.ids) if self.mode == "ids" else 0

    def body(self, sampling):
        sp = json.dumps(sampling, separators=(",", ":")).encode()
        tail = b',"stream":true' + body_extra() + b"}"
        if self.mode == "ids":
            return b'{"input_ids":[' + bytes(self.frag) + b'],"sampling_params":' + sp + tail
        return b'{"text":' + json.dumps(self.text).encode() + b',"sampling_params":' + sp + tail

    def advance(self, out_ids, out_text, turn):
        """Turn `turn` (>= 1) is next: add the reply and piece turn-1."""
        if self.mode == "ids":
            piece = self.conv["pieces"][turn - 1]
            if os.environ.get("OCLOAD_HISTORY", "") == "recorded":
                # Lab only: the history holds a fixed "recorded" reply of the same length, not the server's own: ids taken from
                # the conversation's first prompt at a place that moves with the turn. A judge that replays recorded conversations
                # sends such prompts: the cache hit then ends where the server's own reply began.
                src = self.conv["first"]
                at = (5000 + 997 * turn) % max(1, len(src) - len(out_ids))
                out_ids = src[at:at + len(out_ids)]
            add = list(out_ids) + list(piece if self.conv.get("varied") else piece[:self.new])
            self.ids.extend(add)
            self.frag += b"," + ",".join(map(str, add)).encode()
        else:
            self.text += (out_text or "") + self.conv["piece_texts"][turn - 1]


class Stream:
    """The answer to one /generate call, built from its events. Works with --incremental-streaming-output (each event holds the new
    ids) and without (each event holds all ids so far): it tells them apart by meta_info.completion_tokens."""

    def __init__(self):
        self.ids, self.text, self.meta = [], "", {}
        self.t_first = self.t_last = None
        self.events = 0
        self.cumulative = False
        self.anomalies = []
        self.finished = False
        # Lab only (requests that ask for logprobs): checks inside one run. Each emitted token must sit first in its own top list
        # with the same logprob. lp = [tokens checked, ids that differ, top-1 that differs, tokens the lists skipped, rows not sorted].
        self.lp = [0, 0, 0, 0, 0]
        self.lp_maxdiff = 0.0
        self._lp_done = 0

    def feed(self, doc, t):
        self.events += 1
        meta = doc.get("meta_info") or {}
        if meta:
            self.meta = meta
        oids = doc.get("output_ids") or []
        cc = meta.get("completion_tokens")
        before = len(self.ids)
        if oids:
            if cc is None or len(self.ids) + len(oids) == cc:
                self.ids.extend(oids)
            elif len(oids) == cc:
                self.ids = list(oids)
                self.cumulative = True
            else:
                self.ids.extend(oids)
                self.anomalies.append("ids %d + %d != completion_tokens %s" % (before, len(oids), cc))
        txt = doc.get("text")
        if txt:
            self.text = txt if self.cumulative else self.text + txt
        if len(self.ids) > before:
            if self.t_first is None:
                self.t_first = t
            self.t_last = t
        if meta.get("output_token_logprobs"):
            self._check_logprobs(meta)
        if meta.get("finish_reason") is not None:
            self.finished = True

    def _check_logprobs(self, meta):
        """The event's logprob entries belong to the last len(entries) ids received so far (an event holds its new tokens; a
        cumulative list also ends at the last id). Entries already checked are skipped; a hole before them is counted."""
        try:
            ent = meta.get("output_token_logprobs") or []
            top = meta.get("output_top_logprobs") or []
            start = len(self.ids) - len(ent)
            if start < 0:
                self.lp[3] += -start
                ent, top, start = ent[-start:], (top[-start:] if top else top), 0
            if start > self._lp_done:
                self.lp[3] += start - self._lp_done
            for j, e in enumerate(ent):
                pos = start + j
                if pos < self._lp_done:
                    continue
                self.lp[0] += 1
                if int(e[1]) != int(self.ids[pos]):
                    self.lp[1] += 1
                row = top[j] if j < len(top) else None
                if row:
                    d = abs(float(row[0][0]) - float(e[0]))
                    self.lp_maxdiff = max(self.lp_maxdiff, d)
                    if int(row[0][1]) != int(e[1]) or d > 1e-5:
                        self.lp[2] += 1
                    if any(float(row[i][0]) < float(row[i + 1][0]) for i in range(len(row) - 1)):
                        self.lp[4] += 1
            self._lp_done = max(self._lp_done, len(self.ids))
        except (TypeError, ValueError, IndexError) as e:  # a shape this check does not know: say so, never fail the request
            self.anomalies.append("logprob check: %s: %s" % (type(e).__name__, str(e)[:80]))

    def lp_row(self):
        if not self.lp[0] and not self.lp[3]:
            return {}
        return {"lpc_tokens": self.lp[0], "lpc_id_bad": self.lp[1], "lpc_top1_bad": self.lp[2], "lpc_skipped": self.lp[3],
                "lpc_unsorted": self.lp[4], "lpc_maxdiff": self.lp_maxdiff}


async def _body_chunks(reader, headers):
    if "chunked" in headers.get("transfer-encoding", ""):
        while True:
            line = await reader.readline()
            if not line:
                return
            size = int(line.split(b";")[0].strip() or b"0", 16)
            if size == 0:
                while (await reader.readline()).strip():  # trailers
                    pass
                return
            data = await reader.readexactly(size)
            await reader.readexactly(2)
            yield data
    elif "content-length" in headers:
        left = int(headers["content-length"])
        while left > 0:
            data = await reader.read(min(65536, left))
            if not data:
                return
            left -= len(data)
            yield data
    else:
        while True:
            data = await reader.read(65536)
            if not data:
                return
            yield data


async def post_stream(port, path, body, on_event, host=HOST, timeout=1800.0):
    """POST `body`; call on_event(doc, t) for each SSE data event with t = time.perf_counter() when its bytes arrived.
    Returns (status, error text or None, t_end) where t_end is when the stream closed."""
    async def go():
        reader, writer = await asyncio.open_connection(host, port)
        try:
            head = ("POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                    "Accept: text/event-stream\r\nConnection: close\r\n\r\n" % (path, host, port, len(body))).encode()
            writer.write(head)
            writer.write(body)
            await writer.drain()
            status_line = await reader.readline()
            parts = status_line.split(None, 2)
            status = int(parts[1]) if len(parts) >= 2 else 0
            headers = {}
            while True:
                line = await reader.readline()
                if not line or not line.strip():
                    break
                k, _, v = line.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip().lower()
            buf = b""
            err = None
            async for data in _body_chunks(reader, headers):
                t = time.perf_counter()
                if status != 200:
                    buf += data
                    continue
                buf += data
                while True:
                    cut = buf.find(b"\n\n")
                    if cut < 0:
                        break
                    ev, buf = buf[:cut], buf[cut + 2:]
                    err = _event(ev, on_event, t) or err
            if status == 200 and buf.strip():
                err = _event(buf, on_event, time.perf_counter()) or err
            t_end = time.perf_counter()
            if status != 200:
                return status, "HTTP %d: %s" % (status, buf[:300].decode("utf-8", "replace")), t_end
            return status, err, t_end
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass
    return await asyncio.wait_for(go(), timeout)


def _event(ev, on_event, t):
    err = None
    for line in ev.split(b"\n"):
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            continue
        try:
            doc = json.loads(payload)
        except ValueError:
            err = "bad JSON in a stream event"
            continue
        if isinstance(doc, dict) and "error" in doc:
            err = "stream error: %s" % str(doc["error"])[:300]
            continue
        if isinstance(doc, dict):
            on_event(doc, t)
    return err


META_KEYS = ("prompt_tokens", "cached_tokens", "completion_tokens", "spec_verify_ct", "spec_accept_length", "e2e_latency")


def logprob_digest(meta):
    """Lab only: what the last event's logprob lists held, small enough for a row ({} when the request asked for none).
    lp_out / lp_top: entries in output_token_logprobs / output_top_logprobs; lp_k: entries in the first top list;
    lp_sum: the sum of the tokens' logprobs; lp_top_sum: the sum of every top entry's logprob; lp_top_ids: a hash of the top ids in order.
    Two servers that return the same lists give the same digest."""
    out = meta.get("output_token_logprobs")
    top = meta.get("output_top_logprobs")
    if not out and not top:
        return {}
    d = {"lp_out": len(out or []), "lp_top": len(top or [])}
    try:
        d["lp_sum"] = float(sum(e[0] for e in out or [] if e and e[0] is not None))
        rows = [r for r in top or [] if r]
        if rows:
            d["lp_k"] = len(rows[0])
            d["lp_top_sum"] = float(sum(e[0] for r in rows for e in r if e[0] is not None))
            h = 0
            for r in rows:
                for e in r:
                    h = (h * 1000003 + int(e[1]) + 1) % 2305843009213693951
            d["lp_top_ids"] = h
    except (TypeError, ValueError, IndexError) as e:
        d["lp_error"] = "%s: %s" % (type(e).__name__, str(e)[:80])
    return d


class Rep:
    """One repetition of one rung: `users` slots, each running `per_slot` conversations."""

    def __init__(self, port, convs, users, per_slot, turns, first_turn, new_per_turn, max_new, mode="ids", stagger=0.0,
                 request_timeout=1800.0, rung=None, rep=1, conv_offset=0, host=HOST, on_mark=None):
        self.port, self.host, self.convs, self.users, self.per_slot = port, host, convs, users, per_slot
        self.turns, self.first_turn, self.new, self.max_new, self.mode = turns, first_turn, new_per_turn, max_new, mode
        self.stagger, self.timeout, self.rung, self.rep, self.conv_offset = stagger, request_timeout, rung, rep, conv_offset
        self.sampling = {"temperature": 0, "max_new_tokens": max_new, "ignore_eos": True}
        self.rows = []
        self.t0 = None
        self.lag = []
        self.wrapped = users * per_slot > len(convs)
        # Lab only (the profiling job): on_mark(name, wall_epoch) is called at "rep_start", at "first_turn_done" (the first first-turn of
        # every slot has had its first token) and at "rep_end". None: nothing is called and nothing is stored.
        self.on_mark = on_mark
        self._ft_slots = set()

    def mark(self, name):
        if self.on_mark is not None:
            self.on_mark(name, time.time())

    def conv_index(self, slot, j):
        return (self.conv_offset + slot * self.per_slot + j) % len(self.convs)

    async def request(self, slot, ci, turn, prompt):
        # A conversation with "outs" (make_var_trace.py --out-spread) asks for its own output length each turn, as the judge's load does.
        outs = prompt.conv.get("outs")
        want = int(outs[turn]) if outs and turn < len(outs) else self.max_new
        body = prompt.body(self.sampling if want == self.max_new else dict(self.sampling, max_new_tokens=want))
        st = Stream()
        t_send = time.perf_counter()
        status, err, t_end = None, None, None
        on_event = st.feed
        if self.on_mark is not None and turn == 0 and slot not in self._ft_slots:
            def on_event(doc, t):  # lab only: the first token of this slot's first first-turn; the last slot to get one ends the phase
                st.feed(doc, t)
                if st.t_first is not None and slot not in self._ft_slots:
                    self._ft_slots.add(slot)
                    if len(self._ft_slots) == self.users:
                        self.mark("first_turn_done")
        try:
            status, err, t_end = await post_stream(self.port, "/generate", body, on_event, self.host, self.timeout)
        except asyncio.TimeoutError:
            err, t_end = "timeout after %.0f s" % self.timeout, time.perf_counter()
        except Exception as e:  # noqa: BLE001  refused, reset, bad framing
            err, t_end = "%s: %s" % (type(e).__name__, str(e)[:200]), time.perf_counter()
        meta = {k: st.meta.get(k) for k in META_KEYS if st.meta.get(k) is not None}
        fr = st.meta.get("finish_reason")
        if err is None and st.t_first is None:
            err = "no output token"
        if err is None and not st.finished:
            err = "stream ended without a finish_reason"
        row = {"rung": self.rung, "rep": self.rep, "slot": slot, "conv": ci, "turn": turn,
               "t_send": t_send - self.t0, "t_first": None if st.t_first is None else st.t_first - self.t0,
               "t_last": None if st.t_last is None else st.t_last - self.t0, "t_end": t_end - self.t0,
               "sent_tokens": prompt.sent_tokens(), "want": want, **meta, "events": st.events,
               "finish": fr.get("type") if isinstance(fr, dict) else fr, "error": err, "output_ids": st.ids}
        if "completion_tokens" not in row:
            row["completion_tokens"] = len(st.ids)
        row.update(logprob_digest(st.meta))
        row.update(st.lp_row())
        if st.anomalies:
            row["anomalies"] = st.anomalies[:3]
        return row, st

    async def slot_run(self, slot):
        if self.stagger and slot:
            await asyncio.sleep(self.stagger * slot)
        for j in range(self.per_slot):
            ci = self.conv_index(slot, j)
            prompt = Prompt(self.convs[ci], self.mode, self.first_turn, self.new)
            for turn in range(self.turns):
                row, st = await self.request(slot, ci, turn, prompt)
                self.rows.append(row)
                if row["error"]:
                    break  # the next turn needs this reply
                if turn + 1 < self.turns:
                    prompt.advance(st.ids, st.text, turn + 1)

    async def watch_lag(self, stop):
        """How late the loop wakes from a 10 ms sleep: if the client falls behind, the numbers show it."""
        while not stop.is_set():
            t = time.perf_counter()
            await asyncio.sleep(0.01)
            self.lag.append(time.perf_counter() - t - 0.01)

    async def run(self):
        stop = asyncio.Event()
        self.t0 = time.perf_counter()
        self.epoch0 = time.time()
        watcher = asyncio.ensure_future(self.watch_lag(stop))
        self.mark("rep_start")
        await asyncio.gather(*[self.slot_run(s) for s in range(self.users)])
        stop.set()
        await watcher
        self.mark("rep_end")
        self.wall = max((x["t_end"] for x in self.rows), default=0.0)
        return self.rows

    def lag_summary(self):
        from ocmetrics import percentile
        lag = [x * 1000 for x in self.lag]
        return {"loop_lag_p99_ms": round(percentile(lag, 99) or 0.0, 2), "loop_lag_max_ms": round(max(lag, default=0.0), 2),
                "loop_lag_samples": len(lag)}


def run_rep(*args, **kw):
    rep = Rep(*args, **kw)
    asyncio.run(rep.run())
    return rep
