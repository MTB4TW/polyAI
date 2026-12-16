"""Their policy as a turn server. Runs ONLY in their virtualenv (JAX + their `polytopia_bot` package), started by
tools/kevinz_bot/client.py as `KEVINZ_BOT_PYTHON -I server.py --checkpoint ... --size ...`.

Protocol (stdin -> stdout, binary frames: 4-byte big-endian length, then an .npz without pickles):
  request  {"cmd": json {"op": "turn", "seed": int}, every field of `GameBatch.export()` for one game}
  response {"actions": int32 [k, 3] (family, source, target) of the mover's turn, "info": json}
  request  {"cmd": json {"op": "label"}, the same state fields}
  response {"index": int32 [k] flat catalog indices of every legal entry, "logp": float32 [k] their policy's
            log-probability of each (the product of the family, source and target softmaxes), "value": float32
            (the value head, the mover's side), "info": json}
  request  {"cmd": json {"op": "quit"}}
The server loads the state into its own engine-rs game, plays the mover's whole turn with their code (the raw
policy, or `TurnSearcher` with the settings their Studio serves) and returns the sub-actions it played. Their
raw policy reads only the mover's fog-of-war view (`GameBatch.observe`); their search plans on worlds sampled from
that view (determinize=True), as in their Studio. stdout carries frames only; logs go to stderr.
"""

import argparse
import io
import json
import os
import struct
import sys
import time

# Their Studio's search (src/polytopia_bot/studio/service.py SEARCH): 16 candidate turns, each scored over 64 sampled
# opponent replies with sequential halving, on worlds sampled from the bot's own view.
STUDIO_SEARCH = dict(lanes=16, depth=1, rollout_temperature=1., replies=64, determinize=True)


def read_frame(stream):
    head = stream.read(4)
    if len(head) < 4:
        return None
    (n,) = struct.unpack(">I", head)
    return stream.read(n)


def write_frame(stream, payload: bytes):
    stream.write(struct.pack(">I", len(payload)))
    stream.write(payload)
    stream.flush()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--checkpoint", required=True, help="their final.npz (its final.json beside it)")
    a.add_argument("--size", type=int, required=True)
    a.add_argument("--search", choices=["off", "studio"], default="off")
    a.add_argument("--lanes", type=int, default=None, help="override the search's candidate turns")
    a.add_argument("--replies", type=int, default=None, help="override the search's opponent replies")
    a.add_argument("--sample", action="store_true", help="sample the raw policy instead of its argmax")
    a.add_argument("--max-turns", type=int, default=200, help="the round cap of the game we play (masks agree)")
    a.add_argument("--no-peace", action="store_true")
    args = a.parse_args()

    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # nothing but frames on stdout
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import numpy as np
    from polytopia_bot.rl import network
    from polytopia_bot.rl.distributed import checkpoint_template
    from polytopia_bot.rl.runner import load_checkpoint
    from polytopia_bot.rl.rust_engine import RustGames, dict_to_state

    started = time.time()
    params = load_checkpoint(args.checkpoint, checkpoint_template(args.checkpoint))  # checks its SHA-256
    games = RustGames(args.size, 1, max_turns=args.max_turns, no_peace=args.no_peace)
    act = jax.jit(jax.vmap(lambda p, x, m, k: network.sample(p, x, m, k, size=args.size,
                                                             deterministic=not args.sample)[0],
                           in_axes=(None, 0, 0, 0)))
    searcher = None
    if args.search != "off":
        from polytopia_bot.rl.search import TurnSearcher
        opts = dict(STUDIO_SEARCH)
        if args.lanes:
            opts["lanes"] = args.lanes
        if args.replies:
            opts["replies"] = args.replies
        searcher = TurnSearcher(params, size=args.size, **opts)
    print(json.dumps({"event": "loaded", "seconds": round(time.time() - started, 1), "search": args.search}),
          file=sys.stderr, flush=True)

    def raw_turn(key):
        b = games.batch
        me = int(np.asarray(b.scalars()["current_player"])[0])
        actions = []
        while len(actions) < 1000:
            prepared = games._prepare()
            key, draw = jax.random.split(key)
            choice = act(params, prepared.features, prepared.masks, jax.random.split(draw, 1))
            row = [int(np.asarray(x)[0]) for x in choice]
            if int(np.asarray(games.step(tuple(np.asarray([v], np.int32) for v in row)))[0]) != 0:
                raise RuntimeError(f"their engine rejected their policy's action {row}")
            actions.append(row)
            sc = b.scalars()
            if (int(np.asarray(sc["current_player"])[0]) != me or bool(np.asarray(sc["terminated"])[0])
                    or bool(np.asarray(sc["truncated"])[0])):
                break
        return actions, {}

    # -- teacher labels (op "label", tools/kevinz_distill): their policy's probability of every legal catalog entry --
    from polytopia_bot.rl.actions import shapes as catalog_shapes
    widths = np.array([b for _, b in catalog_shapes(args.size)], np.int64)
    offsets = np.cumsum([0] + [a * b for a, b in catalog_shapes(args.size)])
    encode = jax.jit(jax.vmap(lambda p, x: network.trunk(p, x), in_axes=(None, 0)))
    heads = jax.jit(lambda p, tiles, g: (network.dense(g, p["family"]), network.dense(tiles, p["source"])))
    targets = jax.jit(jax.vmap(lambda p, tiles, g, f, s: network.target_logits(p, tiles, g, f, s),
                               in_axes=(None, None, None, 0, 0)))

    def log_softmax(x):
        x = np.asarray(x, np.float64)
        m = x.max()
        return x - (m + np.log(np.exp(x - m).sum()))

    def label():
        """(flat catalog indices of every legal entry, log-probability of each under their policy, the value).
        The head is autoregressive, so log p(f, s, t) = log p(f) + log p(s | f) + log p(t | f, s), each a softmax
        over the legal entries at that level (network.sample_from's masks). The value is the value head's output
        (the mover's side, the champion's fog-of-war value: it reads the same view as the policy)."""
        prepared = games._prepare()
        tiles, g, value = encode(params, prepared.features)
        tiles, g = tiles[0], g[0]
        flat = np.asarray(games.batch.legal_masks())[0].astype(bool)
        idx = np.flatnonzero(flat)
        if len(idx) == 0:
            return idx.astype(np.int32), np.zeros(0, np.float32), float(np.asarray(value)[0])
        fam = np.searchsorted(offsets, idx, side="right") - 1
        src, tgt = np.divmod(idx - offsets[fam], widths[fam])
        fam_logits, src_logits = (np.asarray(a) for a in heads(params, tiles, g))
        lp_f = np.full(len(fam_logits), -np.inf)
        families = np.unique(fam)
        lp_f[families] = log_softmax(fam_logits[families])
        pairs = sorted(set(zip(fam.tolist(), src.tolist())))
        k = len(pairs)
        bucket = 1 << max(4, (k - 1).bit_length())  # padded to a power of two: a handful of compiled shapes
        pf = np.zeros(bucket, np.int32)
        ps = np.zeros(bucket, np.int32)
        pf[:k], ps[:k] = zip(*pairs)
        tl = np.asarray(targets(params, tiles, g, pf, ps))[:k]
        pair_row = {p: i for i, p in enumerate(pairs)}
        out = np.empty(len(idx), np.float64)
        for f in families:
            in_f = fam == f
            rows = np.unique(src[in_f])
            lp_s = dict(zip(rows.tolist(), log_softmax(src_logits[rows, f])))
            for s in rows:
                sel = np.flatnonzero(in_f & (src == s))
                lp_t = log_softmax(tl[pair_row[(int(f), int(s))]][tgt[sel]])
                out[sel] = lp_f[f] + lp_s[int(s)] + lp_t
        return idx.astype(np.int32), out.astype(np.float32), float(np.asarray(value)[0])

    def search_turn(key):
        state = jax.tree.map(lambda x: np.asarray(x)[0], games.states())
        if not getattr(search_turn, "warm", False):  # compile on the first real state
            searcher.compile(state, jax.random.key(0))
            search_turn.warm = True
        _, plans = searcher.play_turn(state, key)
        actions = [list(map(int, r)) for p in plans for r in np.asarray(p.actions)[:int(p.count)].tolist()]
        return actions, {"plans": len(plans), "overrides": sum(int(p.best) != 0 for p in plans),
                         "fallbacks": int(searcher.fallbacks)}

    while True:
        frame = read_frame(sys.stdin.buffer)
        if frame is None:
            break
        with np.load(io.BytesIO(frame), allow_pickle=False) as data:
            cmd = json.loads(str(data["cmd"]))
            if cmd.get("op") == "quit":
                break
            state = {k: data[k] for k in data.files if k != "cmd"}
        t0 = time.time()
        games.batch.import_(state)
        if cmd.get("op") == "label":
            try:
                idx, logp, value = label()
                err = ""
            except Exception as e:
                idx, logp, value, err = np.zeros(0, np.int32), np.zeros(0, np.float32), 0.0, repr(e)[:500]
            buf = io.BytesIO()
            np.savez(buf, index=idx, logp=logp, value=np.float32(value),
                     info=np.array(json.dumps({"error": err, "seconds": round(time.time() - t0, 4)})))
            write_frame(out, buf.getvalue())
            continue
        key = jax.random.key(int(cmd.get("seed", 0)))
        try:
            actions, info = (search_turn if searcher is not None else raw_turn)(key)
            info["error"] = ""
        except Exception as e:  # reported to the client, which decides what to do
            actions, info = [], {"error": repr(e)[:500]}
        info["seconds"] = round(time.time() - t0, 3)
        buf = io.BytesIO()
        np.savez(buf, actions=np.asarray(actions, dtype=np.int32).reshape(-1, 3), info=np.array(json.dumps(info)))
        write_frame(out, buf.getvalue())


if __name__ == "__main__":
    main()
