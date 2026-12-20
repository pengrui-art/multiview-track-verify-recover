#!/usr/bin/env python3
"""Faithful STILL score_ver.py with optional LoRA merge, resumable shards, VRAM/timing & label-mass audit."""
import argparse
import copy
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch

STILL_SCRIPTS = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/repos/STILL/scripts")
sys.path.insert(0, str(STILL_SCRIPTS))
from still_common import content, encode, images, load  # noqa: E402

WORDS = ("same", "changed", "unseen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="", help="Optional LoRA adapter dir (merged via merge_and_unload)")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().eval()
        print(f"[ver] Merged LoRA adapter: {args.adapter}", flush=True)

    tok = proc.tokenizer
    label_ids = [
        sorted({tok(w, add_special_tokens=False)["input_ids"][0], tok(w.capitalize(), add_special_tokens=False)["input_ids"][0]})
        for w in WORDS
    ]

    items = load(args.items)
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        # Group-preserving sharding for scene-view prefix-sharing efficiency!
        if not args.full and items and items[0]["task"] != "crop":
            unique_g = sorted({it["item"] for it in items})
            my_g = set(unique_g[k::n])
            items = [it for it in items if it["item"] in my_g]
        else:
            items = items[k::n]

    if not items:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("")
        print(f"[ver shard={args.shard}] empty shard -> {args.out}", flush=True)
        return

    def full_fwd(batch):
        texts = [
            proc.apply_chat_template(
                [{"role": "user", "content": content(it)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for it in batch
        ]
        enc = encode(proc, texts, [im for it in batch for im in images(it)], "V", padding=True).to("cuda")
        with torch.no_grad():
            return model(**enc).logits[:, -1].float()

    def shared_fwd(group):
        mark = "\u0001QUESTION\u0001"
        it0 = dict(group[0], q=mark)
        text = proc.apply_chat_template(
            [{"role": "user", "content": content(it0)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre, post = text.split(mark)
        enc = encode(proc, [pre], images(group[0]), "V").to("cuda")
        with torch.no_grad():
            out = model(**enc, use_cache=True)
        cache, n0 = out.past_key_values, enc["input_ids"].shape[1]
        delta = model.model.rope_deltas.view(-1)[0].item()
        logits = []
        for b in range(0, len(group), args.bs):
            sub = group[b:b + args.bs]
            suf = [tok(it["q"] + post, add_special_tokens=False)["input_ids"] for it in sub]
            L = max(map(len, suf))
            ids_t = torch.full((len(sub), L), tok.pad_token_id, dtype=torch.long)
            am = torch.zeros((len(sub), n0 + L), dtype=torch.long)
            am[:, :n0] = 1
            for i, x in enumerate(suf):
                ids_t[i, :len(x)] = torch.tensor(x)
                am[i, n0:n0 + len(x)] = 1
            t = (n0 + torch.arange(L)).view(1, 1, -1).expand(1, len(sub), -1)
            pos = torch.cat([t, (t + delta).expand(3, -1, -1)], 0)
            c = copy.deepcopy(cache)
            if hasattr(c, "layers"):
                for layer in c.layers:
                    for name in ("keys", "values"):
                        v = getattr(layer, name, None)
                        if isinstance(v, torch.Tensor):
                            setattr(layer, name, v.repeat_interleave(len(sub), 0))
                    for name in ("conv_states", "recurrent_states"):
                        d = getattr(layer, name, None)
                        if isinstance(d, dict):
                            for kk, v in d.items():
                                if isinstance(v, torch.Tensor):
                                    d[kk] = v.repeat_interleave(len(sub), 0)
            for name in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
                lst = getattr(c, name, None)
                if isinstance(lst, list):
                    setattr(c, name, [v.repeat_interleave(len(sub), 0) if isinstance(v, torch.Tensor) else v for v in lst])
            with torch.no_grad():
                lg = model(
                    input_ids=ids_t.cuda(),
                    attention_mask=am.cuda(),
                    position_ids=pos.cuda(),
                    past_key_values=c,
                    use_cache=True,
                ).logits.float()
            logits.append(lg[torch.arange(len(sub)), torch.tensor([len(x) - 1 for x in suf])])
            del c
        return torch.cat(logits, 0)

    def probs_and_mass(lg):
        pr = torch.softmax(lg, -1)
        pw = torch.stack([pr[:, idx].sum(-1) for idx in label_ids], -1)
        mass = pw.sum(-1, keepdim=True)
        norm = pw / mass.clamp(min=1e-9)
        return norm.cpu(), mass.squeeze(-1).cpu()

    groups = {}
    for it in items:
        groups.setdefault(it["item"], []).append(it)

    use_full = args.full or items[0]["task"] == "crop"
    if not use_full:
        g0 = max(groups.values(), key=len)[:args.bs]
        try:
            a, _ = probs_and_mass(shared_fwd(g0))
            b, _ = probs_and_mass(full_fwd(g0))
            diff = (a - b).abs().max().item()
        except Exception as ex:
            print(f"[ver shard={args.shard}] prefix sharing raised {type(ex).__name__}: {ex}", flush=True)
            diff = float("inf")
        print(f"[ver shard={args.shard}] prefix-sharing check on {len(g0)} queries: max|dp|={diff:.4f}", flush=True)
        use_full = diff > 0.05

    rows = []
    done = 0
    if use_full and items[0]["task"] == "crop":
        # Flat batching across crop items for maximum GPU throughput!
        for b in range(0, len(items), args.bs):
            sub = items[b:b + args.bs]
            pw, ms = probs_and_mass(full_fwd(sub))
            for it, q, mval in zip(sub, pw.tolist(), ms.tolist()):
                rows.append(dict(
                    id=it["id"], item=it["item"], group=it["group"], gold=it["gold"],
                    obj=it["obj"], kind=it["kind"], query=it["query"],
                    p=[round(x, 5) for x in q], raw_mass=round(float(mval), 5),
                ))
            done += len(sub)
            if (b // args.bs) % 10 == 0:
                print(f"[ver crop shard={args.shard}] {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    else:
        for gi, group in enumerate(groups.values()):
            if use_full:
                pws, mss = [], []
                for b in range(0, len(group), args.bs):
                    pw_b, ms_b = probs_and_mass(full_fwd(group[b:b + args.bs]))
                    pws.append(pw_b)
                    mss.append(ms_b)
                pw, ms = torch.cat(pws, 0), torch.cat(mss, 0)
            else:
                pw, ms = probs_and_mass(shared_fwd(group))
            for it, q, mval in zip(group, pw.tolist(), ms.tolist()):
                rows.append(dict(
                    id=it["id"], item=it["item"], group=it["group"], gold=it["gold"],
                    obj=it["obj"], kind=it["kind"], query=it["query"],
                    p=[round(x, 5) for x in q], raw_mass=round(float(mval), 5),
                ))
            done += len(group)
            if gi % 25 == 0:
                print(f"[ver scene shard={args.shard}] {done}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, out_path)

    pred = [WORDS[max(range(3), key=lambda i: r["p"][i])] for r in rows]
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    mean_mass = sum(r["raw_mass"] for r in rows) / max(len(rows), 1)
    print(json.dumps(dict(
        shard=args.shard, n=len(rows), use_full=use_full,
        mean_raw_mass=round(mean_mass, 4), pred=dict(Counter(pred)),
        peak_vram_gib=round(peak_gb, 3), wall_sec=round(time.time() - t0, 1), out=str(out_path),
    )), flush=True)


if __name__ == "__main__":
    main()
