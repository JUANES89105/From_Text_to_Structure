"""E12. An independent, larger language model reviews the keywords of every record that holds a
keyword the grounding audit (notebook 11) left without an anchor.

The judge receives the record exactly as the extraction model saw it (first 3,000 characters) and
ALL the keywords published for that record, without being told which ones the audit flagged. Each
keyword gets one label (explicit, inferred, field, unsupported, not_a_concept) and a verbatim
passage as evidence. The grounded keywords of the same records are the control: the audit found
them in the record, so the judge should label them explicit.

Run from the repository root, in this order:

    python scripts/e12_ungrounded_judge.py prepare  [--scope all|backbone|sample] [--n N] [--retest 0.05]
    python scripts/e12_ungrounded_judge.py estimate [--count-tokens 30]
    python scripts/e12_ungrounded_judge.py pilot    [--n 20]
    python scripts/e12_ungrounded_judge.py submit
    python scripts/e12_ungrounded_judge.py collect

`prepare` and `estimate` make no paid call. `pilot` sends N single requests so that the cost of the
full run is measured before it is launched. `submit` uses the Message Batches API (half price,
asynchronous); `collect` can be re-run until the batches have ended.

Credentials: ANTHROPIC_API_KEY in the environment or in a `.env` file at the repository root
(ignored by git). Scopus text is licensed: the raw responses, which quote the records, are written
to FTTS_PRIVATE_DIR and never to the repository; `results/e12_ungrounded_llm_judge/` only receives
labels keyed by EID and position.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
import time
from pathlib import Path
from string import Template

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODEL = "claude-opus-5-5"
EFFORT = "medium"            # the default of this model, set explicitly so that it is on record
MAX_TOKENS = 8000            # thinking counts toward the cap; a five-keyword answer is far below it
LABELS = ["explicit", "inferred", "field", "unsupported", "not_a_concept"]
FAILURES = ["judge_refusal", "judge_truncated", "judge_format_error", "judge_request_error"]
BATCH_SIZE = 5000
SEED = C.SEED

# List prices in US$ per million tokens (Anthropic, table of 3 November 2026); batches cost half.
PRICE_IN, PRICE_OUT, PRICE_CACHE_WRITE, PRICE_CACHE_READ, BATCH_FACTOR = 4.00, 20.00, 5.00, 0.20, 0.5

OUT = C.RESULTS / "e12_ungrounded_llm_judge"
PRIVATE = C.PRIVATE_DIR / "e12_ungrounded_llm_judge_private"
PROMPTS = C.SCRIPTS_ROOT / "prompts"
SYSTEM_PROMPT = (PROMPTS / "e12_judge_system.txt").read_text(encoding="utf-8").strip()
USER_TEMPLATE = Template((PROMPTS / "e12_judge_user.txt").read_text(encoding="utf-8").strip())

SCHEMA = {
    "type": "object",
    "properties": {
        "judgements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string"},
                    "label": {"type": "string", "enum": LABELS},
                    "evidence": {"type": "string"},
                },
                "required": ["keyword", "label", "evidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["judgements"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- inputs
def load_inputs():
    """Published keyword lists (original order), audit categories, and the records as seen."""
    kw = C.load_keywords_xlsx(C.REPO_ROOT / "EID_KEYWORDS.xlsx", notebook_semantics=False)
    lists = dict(zip(kw["eid"], kw["keywords"]))
    pk = pd.read_csv(C.RESULTS / "e5_grounding_leakage" / "per_keyword.csv.gz",
                     usecols=["eid", "position", "category"], keep_default_na=False)
    cat = {(e, int(p)): c for e, p, c in zip(pk["eid"], pk["position"], pk["category"])}
    insumo = C.PRIVATE_DIR / "corpus_insumo_DEFINITIVO.csv"
    if not insumo.exists():
        raise FileNotFoundError(f"private records not found: {insumo} (set FTTS_PRIVATE_DIR)")
    records = pd.read_csv(insumo)["insumo"].astype(str)
    rows = C.load_alignment().set_index("eid")["insumo_row"]
    seen = lambda eid: records.iloc[int(rows.loc[eid])][:C.TRUNCATE_CHARS]
    return lists, cat, seen


def backbone_support(lists, cat):
    """Per record, how many ungrounded keywords support an edge of the published backbone."""
    bb = pd.read_csv(C.RESULTS / "e8_topic_modeling" / "crs_backbone_edges.csv")
    pairs = {frozenset((a, b)) for a, b in zip(bb["source"], bb["target"])}
    low = lambda k: str(k).strip().lower()
    out = {}
    for eid, kws in lists.items():
        ks = [low(k) for k in kws]
        out[eid] = sum(1 for i, k in enumerate(ks) if cat.get((eid, i)) == "ungrounded"
                       and any(frozenset((k, o)) in pairs for j, o in enumerate(ks) if j != i and o != k))
    return out


def build_params(record: str, keywords: list[str]) -> dict:
    listing = "\n".join(f"{i}. {k}" for i, k in enumerate(keywords, start=1))
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        # Same two-part layout as the extraction prompt of notebook 1: a short system message that
        # fixes the output form, and a user template with the rules and the record.
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": USER_TEMPLATE.substitute(texto=record, keywords=listing)}],
        # Thinking is always on for this model and sampling parameters are not accepted, so the judge
        # is not deterministic; `prepare --retest` re-judges a share of the records to measure that.
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }


_ws = re.compile(r"\s+")
_norm = lambda s: _ws.sub(" ", str(s)).strip().strip("\"'“”‘’.…").casefold()


def parse_message(message, keywords: list[str], record: str) -> list[dict]:
    """One row per keyword. A failed request yields a failure label for each of its keywords."""
    def failed(reason):
        return [{"position": i, "label": reason, "evidence": "", "evidence_verbatim": False,
                 "evidence_words": 0, "keyword_echoed": False} for i in range(len(keywords))]

    if message.stop_reason == "refusal":
        return failed("judge_refusal")
    if message.stop_reason == "max_tokens":
        return failed("judge_truncated")
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        items = json.loads(text)["judgements"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return failed("judge_format_error")
    if len(items) != len(keywords):
        return failed("judge_format_error")
    rec = _norm(record)
    rows = []
    for i, (k, it) in enumerate(zip(keywords, items)):
        ev = str(it.get("evidence", ""))
        rows.append({"position": i, "label": it.get("label", "judge_format_error"), "evidence": ev,
                     "evidence_verbatim": bool(_norm(ev)) and _norm(ev) in rec,
                     "evidence_words": len(ev.split()),
                     "keyword_echoed": _norm(it.get("keyword", "")) == _norm(k)})
    return rows


def usage_dict(message) -> dict:
    u = message.usage
    return {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0}


def cost_usd(u: dict, batch: bool) -> float:
    c = (u["input_tokens"] * PRICE_IN + u["output_tokens"] * PRICE_OUT
         + u["cache_creation_input_tokens"] * PRICE_CACHE_WRITE + u["cache_read_input_tokens"] * PRICE_CACHE_READ) / 1e6
    return c * (BATCH_FACTOR if batch else 1.0)


def client():
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(C.REPO_ROOT / ".env")
    return anthropic.Anthropic()


def read_manifest() -> pd.DataFrame:
    path = OUT / "manifest.csv"
    if not path.exists():
        sys.exit("run `prepare` first")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- commands
def cmd_prepare(args):
    lists, cat, _ = load_inputs()
    support = backbone_support(lists, cat)
    rows = []
    for eid, kws in lists.items():
        n_u = sum(cat.get((eid, i)) == "ungrounded" for i in range(len(kws)))
        if n_u:
            rows.append({"eid": eid, "n_keywords": len(kws), "n_ungrounded": n_u,
                         "n_ungrounded_on_backbone_edge": support[eid]})
    man = pd.DataFrame(rows)
    universe = len(man)
    if args.scope == "backbone":
        man = man[man["n_ungrounded_on_backbone_edge"] > 0]
    elif args.scope == "sample":
        man = man.sample(n=min(args.n, len(man)), random_state=SEED).sort_index()
    man = man.reset_index(drop=True)
    man.insert(0, "replicate", 1)
    if args.retest > 0:                                    # second, independent judgement of a random share
        again = man.sample(frac=args.retest, random_state=SEED).assign(replicate=2)
        man = pd.concat([man, again], ignore_index=True)
    man.insert(0, "custom_id", [f"r{i:06d}" for i in range(len(man))])
    OUT.mkdir(parents=True, exist_ok=True)
    man.to_csv(OUT / "manifest.csv", index=False)
    first = man[man["replicate"] == 1]
    info = {"scope": args.scope, "records_with_an_ungrounded_keyword": universe, "records_selected": len(first),
            "requests": len(man), "retest_requests": int((man["replicate"] == 2).sum()),
            "keywords_to_judge": int(first["n_keywords"].sum()), "ungrounded_keywords": int(first["n_ungrounded"].sum()),
            "ungrounded_on_backbone_edge": int(first["n_ungrounded_on_backbone_edge"].sum()),
            "model": MODEL, "effort": EFFORT, "seed": SEED}
    C.write_json(info, OUT / "manifest_info.json")
    print(json.dumps(info, indent=1))


def cmd_estimate(args):
    man = read_manifest()
    lists, _, seen = load_inputs()
    chars = sum(len(json.dumps(build_params(seen(e), lists[e])["messages"])) for e in man["eid"])
    sys_chars = len(SYSTEM_PROMPT)
    est_in = (chars + sys_chars * len(man)) / 3.5          # rough; replaced by a count when a key is available
    note = "characters / 3.5"
    if args.count_tokens:
        try:
            cl = client()
            sample = man.sample(n=min(args.count_tokens, len(man)), random_state=SEED)
            counted, ch = 0, 0
            for e in sample["eid"]:
                p = build_params(seen(e), lists[e])
                counted += cl.messages.count_tokens(model=MODEL, system=p["system"], messages=p["messages"]).input_tokens
                ch += len(json.dumps(p["messages"])) + sys_chars
            est_in = (chars + sys_chars * len(man)) * counted / ch
            note = f"token count of {len(sample)} requests, scaled"
        except Exception as exc:                           # no credentials or no network: keep the rough figure
            print(f"token counting unavailable ({type(exc).__name__}); using characters / 3.5")
    print(f"requests: {len(man)} | estimated input tokens: {est_in / 1e6:.2f} M ({note})")
    for out_per_req in (400, 800, 1200):
        u = {"input_tokens": est_in, "output_tokens": out_per_req * len(man),
             "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        print(f"  if a request returns {out_per_req} output tokens (thinking included): "
              f"US${cost_usd(u, batch=True):,.0f} as a batch, US${cost_usd(u, batch=False):,.0f} synchronously")
    print("the pilot measures the output tokens per request; run it before `submit`")


def cmd_pilot(args):
    import anthropic
    man = read_manifest()
    lists, cat, seen = load_inputs()
    cl = client()
    sample = man[man["replicate"] == 1].sample(n=min(args.n, len(man)), random_state=SEED)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    total = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    rows = []
    with open(PRIVATE / "pilot_raw.jsonl", "w", encoding="utf-8") as fh:
        for eid in sample["eid"]:
            record, kws = seen(eid), lists[eid]
            try:
                msg = cl.messages.create(**build_params(record, kws))
            except anthropic.RateLimitError:
                time.sleep(30)
                msg = cl.messages.create(**build_params(record, kws))
            except anthropic.APIStatusError as exc:
                print(f"{eid}: API error {exc.status_code}: {exc.message}")
                continue
            except anthropic.APIConnectionError as exc:
                print(f"{eid}: connection error: {exc}")
                continue
            u = usage_dict(msg)
            for k in total:
                total[k] += u[k]
            parsed = parse_message(msg, kws, record)
            fh.write(json.dumps({"eid": eid, "stop_reason": msg.stop_reason, "usage": u, "judgements": parsed,
                                 "request_id": msg._request_id}, ensure_ascii=False) + "\n")
            for r in parsed:
                rows.append({"eid": eid, "keyword": kws[r["position"]], "audit": cat.get((eid, r["position"])),
                             "label": r["label"], "evidence_verbatim": r["evidence_verbatim"], "evidence": r["evidence"][:70]})
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no request succeeded")
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    print("\nlabel by audit category\n", pd.crosstab(df["audit"].eq("ungrounded").map({True: "ungrounded", False: "grounded"}), df["label"]))
    n = df["eid"].nunique()
    print(f"\n{n} requests | usage {total} | cost US${cost_usd(total, batch=False):.2f}")
    scale = len(man) / n
    full = {k: v * scale for k, v in total.items()}
    print(f"output tokens per request: {total['output_tokens'] / n:.0f} | projected cost of the {len(man)} requests "
          f"as a batch: US${cost_usd(full, batch=True):,.0f}")


def cmd_submit(args):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    man = read_manifest()
    lists, _, seen = load_inputs()
    cl = client()
    state = OUT / "batches.json"
    if state.exists() and not args.force:
        sys.exit(f"{state} exists: the batches were already submitted (use --force to submit again)")
    ids = []
    for start in range(0, len(man), BATCH_SIZE):
        chunk = man.iloc[start:start + BATCH_SIZE]
        # Fallback models are not requested: batches do not accept them, and a second model would
        # mix two judges. A refusal is recorded as `judge_refusal`.
        reqs = [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**build_params(seen(e), lists[e])))
                for cid, e in zip(chunk["custom_id"], chunk["eid"])]
        b = cl.messages.batches.create(requests=reqs)
        ids.append(b.id)
        print(f"batch {b.id}: {len(reqs)} requests, status {b.processing_status}")
    C.write_json({"batch_ids": ids, "submitted_utc": C.now_utc(), "model": MODEL, "effort": EFFORT,
                  "requests": len(man)}, state)


def cmd_collect(args):
    man = read_manifest().set_index("custom_id")
    lists, cat, seen = load_inputs()
    cl = client()
    ids = json.loads((OUT / "batches.json").read_text())["batch_ids"]
    batches = [cl.messages.batches.retrieve(i) for i in ids]
    for b in batches:
        print(f"batch {b.id}: {b.processing_status} {b.request_counts}")
    if any(b.processing_status != "ended" for b in batches):
        sys.exit("not all batches have ended; run `collect` again later")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    total = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    rows, outcomes = [], {}
    with gzip.open(PRIVATE / "raw_results.jsonl.gz", "wt", encoding="utf-8") as fh:
        for b in batches:
            for res in cl.messages.batches.results(b.id):
                eid, rep = man.loc[res.custom_id, "eid"], int(man.loc[res.custom_id, "replicate"])
                kws, record = lists[eid], seen(eid)
                kind = res.result.type
                outcomes[kind] = outcomes.get(kind, 0) + 1
                if kind == "succeeded":
                    msg = res.result.message
                    u = usage_dict(msg)
                    for k in total:
                        total[k] += u[k]
                    parsed = parse_message(msg, kws, record)
                    fh.write(json.dumps({"custom_id": res.custom_id, "eid": eid, "replicate": rep,
                                         "stop_reason": msg.stop_reason, "usage": u, "judgements": parsed},
                                        ensure_ascii=False) + "\n")
                else:
                    parsed = [{"position": i, "label": "judge_request_error", "evidence_verbatim": False,
                               "evidence_words": 0, "keyword_echoed": False} for i in range(len(kws))]
                for r in parsed:
                    rows.append({"eid": eid, "replicate": rep, "position": r["position"],
                                 "keyword": kws[r["position"]], "audit_category": cat.get((eid, r["position"])),
                                 "label": r["label"], "evidence_verbatim": r["evidence_verbatim"],
                                 "evidence_words": r["evidence_words"], "keyword_echoed": r["keyword_echoed"]})
    df = pd.DataFrame(rows).sort_values(["replicate", "eid", "position"])
    df.to_csv(OUT / "judgements.csv", index=False)       # labels only: the quoted passages stay private
    import anthropic
    meta = C.env_metadata(experiment="E12 ungrounded keywords reviewed by a larger model", model=MODEL,
                          effort=EFFORT, max_tokens=MAX_TOKENS, batch_ids=ids, request_outcomes=outcomes,
                          usage=total, cost_usd_batch=round(cost_usd(total, batch=True), 2),
                          anthropic_sdk=anthropic.__version__, llm_calls=int(sum(outcomes.values())),
                          prompt_sha256={"system": C.sha256(PROMPTS / "e12_judge_system.txt"),
                                         "user": C.sha256(PROMPTS / "e12_judge_user.txt")},
                          completed_utc=C.now_utc())
    C.write_json(meta, OUT / "metadata.json")
    first = df[df["replicate"] == 1]
    print(f"\nrequests {outcomes} | usage {total} | cost US${cost_usd(total, batch=True):.2f}")
    print(pd.crosstab(first["audit_category"].eq("ungrounded").map({True: "ungrounded", False: "grounded"}), first["label"]))
    print("written:", OUT / "judgements.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--scope", choices=["all", "backbone", "sample"], default="all")
    p.add_argument("--n", type=int, default=2000, help="records for --scope sample")
    p.add_argument("--retest", type=float, default=0.05, help="share of records judged a second time")
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("estimate")
    p.add_argument("--count-tokens", type=int, default=0, help="count tokens of N requests through the API (free)")
    p.set_defaults(fn=cmd_estimate)
    p = sub.add_parser("pilot")
    p.add_argument("--n", type=int, default=20)
    p.set_defaults(fn=cmd_pilot)
    p = sub.add_parser("submit")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("collect")
    p.set_defaults(fn=cmd_collect)
    args = ap.parse_args()
    random.seed(SEED)
    args.fn(args)


if __name__ == "__main__":
    main()
