"""
Pre-registered multi-model agent study (revision R2) - call runner.

Usage (Kaggle or local):
  python prereg_run.py --model openai:gpt-4o-2024-08-06
  python prereg_run.py --model openai:gpt-6-luna
  python prereg_run.py --model anthropic:claude-sonnet-5-5
  python prereg_run.py --model openrouter:meta-llama/llama-3.3-70b-instruct
  python prereg_run.py --model groq:openai/gpt-oss-120b
  python prereg_run.py --model gemini:gemini-3.8-flash          (optional)
  add --mock to test without API calls; --workers N (default 6); --limit N for a short test.

Only agent DECISIONS are collected. All downstream metrics are computed offline by the
replication package (prereg_replay.py), which rebuilds every partition with prereg_core.py.
The run is resumable: calls already present in the log are skipped.
"""
import argparse, json, os, sys, time, threading, hashlib, random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import urllib.request, urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prereg_core as P

# ───────────────────────── provider wrappers (plain HTTP, no SDK-version issues) ─────────────────────────
def _key(name):
    v = os.getenv(name)
    if not v:
        try:
            from kaggle_secrets import UserSecretsClient
            v = UserSecretsClient().get_secret(name)
        except Exception:
            v = None
    if not v: raise RuntimeError(f"secret {name} not found")
    return v

def _post(url, headers, body, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**headers, "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:2000]}

OPENAI_COMPAT = {"openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
                 "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
                 "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")}

class Provider:
    """One model. Requests temperature 0; if the model rejects a parameter, it is dropped once and the
    deviation is recorded in every log record (params_used)."""
    def __init__(self, spec, mock=False):
        self.provider, self.model = spec.split(":", 1)
        self.mock = mock; self.lock = threading.Lock()
        self.params = {"temperature": 0}
        if not mock:
            if self.provider in OPENAI_COMPAT: self.key = _key(OPENAI_COMPAT[self.provider][1])
            elif self.provider == "anthropic": self.key = _key("ANTHROPIC_API_KEY")
            elif self.provider == "gemini": self.key = _key("GEMINI_API_KEY")
            else: raise ValueError(self.provider)

    def _once(self, system, user):
        if self.mock:
            time.sleep(0.01)
            blk = '"flagged_rows_action": "keep", "row_drop_reason": "mock", ' if "flagged_rows_action" in system else ""
            return 200, {"text": '{"operations": ["mock"], ' + blk + '"columns_to_drop": []}', "model": "mock", "finish": "stop", "usage": {}}
        p = dict(self.params)
        if self.provider in OPENAI_COMPAT:
            base = OPENAI_COMPAT[self.provider][0]
            body = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], **p}
            st, j = _post(f"{base}/chat/completions", {"authorization": f"Bearer {self.key}"}, body)
            if st != 200: return st, j
            ch = j["choices"][0]
            return st, {"text": ch["message"].get("content") or "", "model": j.get("model"), "finish": ch.get("finish_reason"),
                        "usage": j.get("usage", {}), "fingerprint": j.get("system_fingerprint")}
        if self.provider == "anthropic":
            body = {"model": self.model, "max_tokens": 4096, "system": system, "messages": [{"role": "user", "content": user}], **p}
            st, j = _post("https://api.anthropic.com/v1/messages", {"x-api-key": self.key, "anthropic-version": "2023-06-01"}, body)
            if st != 200: return st, j
            txt = "\n".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
            return st, {"text": txt, "model": j.get("model"), "finish": j.get("stop_reason"), "usage": j.get("usage", {})}
        if self.provider == "gemini":
            gc = {"maxOutputTokens": 8192}
            if "temperature" in p: gc["temperature"] = p["temperature"]
            body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": gc}
            st, j = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.key}", {}, body)
            if st != 200: return st, j
            cand = (j.get("candidates") or [{}])[0]
            txt = "".join(x.get("text", "") for x in cand.get("content", {}).get("parts", []))
            return st, {"text": txt, "model": j.get("modelVersion"), "finish": cand.get("finishReason"), "usage": j.get("usageMetadata", {})}

    def call(self, system, user, retries=6):
        last = None
        for a in range(retries):
            st, j = self._once(system, user)
            if st == 200: return j, None
            err = str(j.get("error", j))[:600]; last = f"HTTP {st}: {err}"
            if st == 400 and "temperature" in err.lower() and "temperature" in self.params:
                with self.lock: self.params.pop("temperature", None)      # model does not accept temperature
                continue
            if st in (429, 500, 502, 503, 504, 529) or st >= 500:
                time.sleep(min(60, 2 ** a + random.random())); continue
            break
        return None, last

# ───────────────────────── run ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mock", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None); ap.add_argument("--data_dir", default=None)
    a = ap.parse_args()
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    out = Path(a.out) if a.out else base / "prereg_runs"; out.mkdir(parents=True, exist_ok=True)
    tag = a.model.replace(":", "__").replace("/", "_") + ("__MOCK" if a.mock else "")
    log_path = out / f"decisions_{tag}.jsonl"
    data_sha = P.check_data(a.data_dir)
    protocol_sha = P.sha256_file(Path(P.__file__).resolve().parent / "PREREGISTRATION.md") \
        if (Path(P.__file__).resolve().parent / "PREREGISTRATION.md").exists() else None
    prov = Provider(a.model, mock=a.mock)

    # pre-flight: one tiny call; abort if the model cannot be queried
    j, err = prov.call("Reply with the JSON object {\"ok\": true} and nothing else.", "ping")
    if err: raise SystemExit(f"PRE-FLIGHT FAILED for {a.model}: {err}")
    print(f"pre-flight OK | requested={a.model} | returned={j.get('model')} | finish={j.get('finish')} | params={prov.params}")

    done = set()
    if log_path.exists():
        for line in open(log_path):
            try:
                r = json.loads(line)
                if not r.get("error"): done.add(r["call_id"])
            except Exception:
                pass
    todo = [x for x in P.all_calls() if x[3] not in done]
    if a.limit: todo = todo[:a.limit]
    print(f"{len(done)} calls already logged; {len(todo)} to run with {a.workers} workers -> {log_path}")
    wlock = threading.Lock(); t0 = time.time(); n_ok = n_err = 0

    def work(item):
        c, s, k, cid = item
        system, user, meta = P.build_call(c, s, a.data_dir)
        t = time.time(); j, err = prov.call(system, user)
        rec = dict(call_id=cid, protocol=P.PROTOCOL_VERSION, protocol_sha256=protocol_sha, cell=c, split_seed=s, repeat=k,
                   provider=prov.provider, model_requested=prov.model, params_used=dict(prov.params),
                   prompt_hash=P.phash(system), user_hash=P.phash(user), user=user, meta=meta,
                   timestamp=datetime.now(timezone.utc).isoformat(), latency_sec=round(time.time() - t, 2))
        if err:
            rec["error"] = err
        else:
            parsed = P.parse_json(j["text"])
            rec.update(model_returned=j.get("model"), finish_reason=j.get("finish"), usage=j.get("usage"),
                       raw_output=j["text"], **P.score_decision(c, meta, parsed))
        with wlock:
            with open(log_path, "a") as f: f.write(json.dumps(rec, default=str) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            if r.get("error"): n_err += 1
            else: n_ok += 1
            if i % 50 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} | ok {n_ok} | errors {n_err} | {time.time() - t0:.0f}s", flush=True)
    print("done:", log_path, "| errors:", n_err, "(re-run the same command to retry failed calls)")

if __name__ == "__main__":
    main()
