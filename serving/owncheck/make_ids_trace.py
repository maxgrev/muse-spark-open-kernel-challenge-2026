#!/usr/bin/env python3
"""Own check: build the token-id trace the load client sends. Lab only.

  python3 serving/owncheck/make_ids_trace.py --tokenizer $KEEP/lab/target --out $KEEP/lab/owncheck_trace.json \
      [--chat-trace $KEEP/lab/trace.json] [--lab $KEEP/lab] [--conversations 40] [--no-text]

Input is the lab's chat trace (serving/lab/nebius_trace.py: real OpenHands coding trajectories from the public set
nebius/SWE-rebench-openhands-trajectories, CC-BY-4.0, cut to the judge's shape; its metadata says `trace_kind` dataset or, on a
fallback, synthetic). With no --chat-trace file this script runs nebius_trace.py first and writes it to LAB/trace.json.

Output: {"metadata": {...}, "conversations": [{"first": [74,160 ids], "pieces": [[753 ids] x 12], "first_text": str, "piece_texts": [str x 12]}]}.
  first   the first turn: the chat template over turn 0's messages with the generation prompt, as one token list. A prompt longer than
          74,160 loses its excess from just after the first 4,096 ids (the system prompt stays whole, the end of the prompt stays whole).
  pieces  the later turns' new text (the real tool outputs and user messages of the conversation), joined, tokenised without the chat
          template and cut into 753-id pieces. A conversation whose later text is short repeats it (counted in the metadata).
  texts   the same ids decoded, for `--body text`. The server tokenises them again; the counts then differ a little from the ids.
The load client appends the model's own 220 reply ids and the next piece to the running prompt, so the cache hit is about 0.92.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.abspath(os.path.join(HERE, ".."))
for p in (os.path.join(SERVING, "lab"), os.path.join(SERVING, "level2"), os.path.join(SERVING, "harness")):
    if p not in sys.path:
        sys.path.insert(0, p)

FIRST_TURN, PIECE, PIECES, KEEP_HEAD = 74160, 753, 12, 4096


def say(msg):
    print("%s make_ids_trace: %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


def first_ids(tok, messages, first_turn=FIRST_TURN, chat_ids=None):
    """(ids of exactly first_turn tokens or None, removed, template_used)."""
    import routes_job as rj
    chat_ids = chat_ids or rj.chat_ids
    template = True
    try:
        ids = chat_ids(tok, messages, True)
    except Exception:  # noqa: BLE001  a template that refuses these messages: plain role tags, as routes_job does
        template = False
        text = "".join("<|%s|>\n%s\n" % (m["role"], m["content"]) for m in messages) + "<|assistant|>\n"
        ids = rj.as_ids(tok.encode(text, add_special_tokens=False))
    if len(ids) < first_turn:
        return None, 0, template
    excess = len(ids) - first_turn
    if excess:
        head = min(KEEP_HEAD, first_turn // 8)
        ids = ids[:head] + ids[head + excess:]
    return ids, excess, template


def piece_ids(tok, turns, pieces=PIECES, piece=PIECE, fallback=None):
    """(pieces, cycled): `pieces` lists of `piece` ids from the text of turns[1:]."""
    import routes_job as rj
    text = "\n\n".join(m["content"] for t in turns[1:] for m in t["messages"] if m.get("content"))
    stream = rj.as_ids(tok.encode(text, add_special_tokens=False)) if text else []
    cycled = False
    need = pieces * piece
    if len(stream) < need:
        cycled = True
        base = stream or list(fallback or [])
        if not base:
            return None, cycled
        stream = (base * (need // len(base) + 1))[:need]
    return [stream[i * piece:(i + 1) * piece] for i in range(pieces)], cycled


def convert(conv, tok, with_text=True, first_turn=FIRST_TURN, piece=PIECE, pieces=PIECES):
    """One chat-trace conversation (a list of turns) to an ids conversation, or (None, why)."""
    if len(conv) < 2:
        return None, "one turn"
    ids, removed, template = first_ids(tok, conv[0]["messages"], first_turn)
    if ids is None:
        return None, "first turn under %d ids" % first_turn
    ps, cycled = piece_ids(tok, conv, pieces, piece, fallback=ids[-piece:])
    if ps is None:
        return None, "no text for the pieces"
    out = {"first": ids, "pieces": ps, "removed": removed, "cycled": cycled, "template": template}
    if with_text:
        out["first_text"] = tok.decode(ids, skip_special_tokens=False)
        out["piece_texts"] = [tok.decode(p, skip_special_tokens=False) for p in ps]
    return out, None


def build(chat_convs, tok, want, with_text=True, workers=8):
    out, dropped = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(convert, c, tok, with_text) for c in chat_convs]
        for f in futs:
            if len(out) >= want:
                f.cancel()
                continue
            c, why = f.result()
            if c is None:
                dropped[why] = dropped.get(why, 0) + 1
            else:
                out.append(c)
    return out, dropped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="the model folder (tokenizer.json, chat_template.jinja)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat-trace")
    ap.add_argument("--lab", default=os.path.join(os.environ.get("KEEP", "/workspace/keep"), "lab"))
    ap.add_argument("--conversations", type=int, default=40)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    t0 = time.time()
    chat = a.chat_trace or os.path.join(a.lab, "trace.json")
    if not os.path.exists(chat):
        import nebius_trace
        say("no chat trace at %s: building it (nebius_trace.py: dataset download, scan, shaping)" % chat)
        os.makedirs(a.lab, exist_ok=True)
        nebius_trace.main(["--lab", a.lab, "--out", chat, "--no-wait", "--tokenizer", a.tokenizer, "--conversations", str(a.conversations + 8)])
    with open(chat) as f:
        doc = json.load(f)
    say("chat trace: %d conversations, %.0f s so far" % (len(doc["conversations"]), time.time() - t0))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    convs, dropped = build(doc["conversations"], tok, a.conversations, not a.no_text, a.workers)
    if not convs:
        say("no conversation fits: %s" % json.dumps(dropped))
        return 1
    meta = dict(doc.get("metadata") or {})
    meta.update(ids_builder="serving/owncheck/make_ids_trace.py", tokenizer=os.path.basename(a.tokenizer.rstrip("/")), first_turn=FIRST_TURN,
                piece=PIECE, pieces=PIECES, conversations=len(convs), dropped=dropped, text=not a.no_text,
                removed_mean=round(sum(c["removed"] for c in convs) / len(convs), 1), cycled_conversations=sum(1 for c in convs if c["cycled"]),
                template_conversations=sum(1 for c in convs if c["template"]), seconds=round(time.time() - t0, 1))
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"metadata": meta, "conversations": [{k: v for k, v in c.items() if k not in ("removed", "cycled", "template")} for c in convs]},
                  f, separators=(",", ":"))
    os.replace(tmp, a.out)
    say("wrote %d conversations to %s (%.1f MB) in %.0f s; dropped %s; cycled %d; excess removed on average %.0f ids" % (
        len(convs), a.out, os.path.getsize(a.out) / 1e6, time.time() - t0, json.dumps(dropped), meta["cycled_conversations"], meta["removed_mean"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
