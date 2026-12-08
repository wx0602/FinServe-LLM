"""Score anonymous exported dialogue panels using the configured relay.

Run on a trusted API client. Credentials are read from the process environment
or an interactive prompt. Keep one client directory and ledger for this round.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from getpass import getpass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import time
from urllib import error, request
from uuid import uuid4

METRICS = ("Correctness", "Relevance", "Completeness", "Context Understanding", "Service Quality")
ENDPOINT = os.environ.get("FINANCE_RELAY_BASE_URL") or "https://api.deepseek.com"
OFFICIAL_ENDPOINT = "https://api.deepseek.com"
CAP_CNY = 25.0

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    Path(fp.name).replace(path)

class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def open_api(url, key, body=None):
    if not url.startswith((ENDPOINT + "/", OFFICIAL_ENDPOINT + "/")):
        raise ValueError("Unexpected API destination")
    proxy = request.ProxyHandler() if url.startswith(OFFICIAL_ENDPOINT + "/") else request.ProxyHandler({})
    opener = request.build_opener(proxy, NoRedirect())
    req = request.Request(url, data=None if body is None else json.dumps(body, ensure_ascii=False).encode(),
                          headers={"Authorization":"Bearer " + key, "Content-Type":"application/json"})
    try:
        with opener.open(req, timeout=150) as response:
            return json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"Judge endpoint returned HTTP {exc.code}") from None
    except (error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Judge connection failed: {type(exc).__name__}") from None

def key_from_process(endpoint):
    name = "DEEPSEEK_API_KEY" if endpoint == OFFICIAL_ENDPOINT else "FINANCE_RELAY_API_KEY"
    key = os.environ.get(name) or getpass("Judge API key: ")
    if not key.strip():
        raise ValueError("A relay API key is required")
    return key.strip()

def validate_lock(cfg):
    fields = ("requested_model", "response_model", "revision", "revision_evidence", "tariff_evidence")
    if any(not str(cfg.get(name, "")).strip() for name in fields):
        raise ValueError("Document the relay model, concrete upstream revision, and CNY tariff")
    if "deepseek-v4-pro" not in cfg["requested_model"].lower().replace("_","-"):
        raise ValueError("The comparison requires the existing DeepSeek V4 Pro Judge")
    version = cfg["revision"]
    endpoint = cfg.get("base_url")
    official_mapping = (endpoint == OFFICIAL_ENDPOINT and cfg.get("revision_source_kind") == "official_model_mapping"
                        and cfg["revision_evidence"].startswith("https://api-docs.deepseek.com/"))
    if version.lower() == "deepseek-v4-pro" or not (official_mapping or version == cfg["response_model"] or cfg.get("system_fingerprint")):
        raise ValueError("A concrete Judge revision and accepted evidence are required")
    if endpoint not in (ENDPOINT, OFFICIAL_ENDPOINT):
        raise ValueError("Unexpected Judge endpoint")
    prices = cfg["prices_cny_per_million"]
    for name in ("input_miss", "input_hit", "output"):
        if not isinstance(prices[name], (int, float)) or not math.isfinite(prices[name]) or prices[name] < 0:
            raise ValueError(f"Invalid tariff field {name}")
    if prices["input_hit"] > prices["input_miss"]:
        raise ValueError("Cached token rate must not exceed uncached rate")

def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def event(ledger, row):
    with ledger.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({"time":time.time(), **row}, ensure_ascii=False) + "\n")
        fp.flush()
        os.fsync(fp.fileno())

def account(ledger):
    charges, unfinished, attempts = 0.0, set(), {}
    if not ledger.exists():
        return charges, unfinished, attempts
    for line in ledger.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        charges += row["budget_delta_cny"]
        attempt = row["attempt_id"]
        if row["status"] == "reserved":
            unfinished.add(attempt)
        elif row["status"] in ("ok","retry_allowed_reserve_held"):
            unfinished.discard(attempt)
        else:
            unfinished.add(attempt)
        attempts[attempt] = row
    return charges, unfinished, attempts

@contextmanager
def exclusive(path):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        yield
    finally:
        os.close(descriptor)
        path.unlink()

def reserve(item, settings, prices):
    prompt_bound = 128 + sum(len(m["content"].encode("utf-8")) + 32 for m in item["messages"])
    return (prompt_bound * prices["input_miss"] + settings["max_tokens"] * prices["output"]) / 1e6

def input_bytes(item):
    return 128 + sum(len(m["content"].encode("utf-8")) + 32 for m in item["messages"])

def batch_estimate(queue, settings, prices, root):
    measurements = []
    for package in root.glob("*/requests.json"):
        panel = load(package)
        by_id = {item["sample_id"]:item for item in panel["requests"]}
        for path in (package.parent/"results").glob("*.json"):
            row = load(path)
            item = by_id.get(row["sample_id"])
            if item is None or row["payload_hash"] != item["payload_hash"]:
                continue
            count = len(json.loads(item["messages"][-1]["content"])["candidates"])
            measurements.append((row["usage"]["prompt_tokens"] / input_bytes(item),
                                 row["usage"]["completion_tokens"] / count))
    if not measurements:
        return sum(reserve(item, settings, prices) for item in queue), "UTF-8 and max-output first-call reserve"
    def high(values):
        ordered = sorted(values)
        return ordered[math.ceil(.9*len(ordered))-1] * 1.2
    p_ratio = min(1, high(r[0] for r in measurements))
    c_per_candidate = high(r[1] for r in measurements)
    total = 0
    for item in queue:
        candidates = len(json.loads(item["messages"][-1]["content"])["candidates"])
        tokens_in = math.ceil(input_bytes(item) * p_ratio)
        tokens_out = min(settings["max_tokens"], math.ceil(candidates * c_per_candidate))
        total += (tokens_in * prices["input_miss"] + tokens_out * prices["output"]) / 1e6
    return 1.1 * total, "observed prompt/answer token usage at peak tariff, with 20% token and 10% retry margins"

def off_peak(now):
    china = datetime.fromtimestamp(now, timezone(timedelta(hours=8)))
    minutes = china.hour * 60 + china.minute
    return china.weekday() >= 5 or not (540 <= minutes < 720 or 840 <= minutes < 1080)

def wait_for_off_peak():
    reported = False
    while True:
        now = time.time()
        if off_peak(now) and off_peak(now + 180):
            return
        if not reported:
            print("Waiting for the official DeepSeek off-peak window",flush=True)
            reported = True
        time.sleep(30)


def cost(usage, prices):
    n = usage["prompt_tokens"]
    hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
    hit = max(0, min(n, hit))
    return ((n-hit)*prices["input_miss"] + hit*prices["input_hit"] +
            usage["completion_tokens"]*prices["output"]) / 1e6

def valid_scores(text, messages):
    try:
        rows = json.loads(text)["scores"]
        candidates = json.loads(messages[-1]["content"])["candidates"]
        expected = {item["candidate_id"] for item in candidates}
        return (len(rows) == len(expected) and {row["candidate_id"] for row in rows} == expected
                and all(set(row["metrics"]) == set(METRICS) and
                        all(type(n) is int and 1 <= n <= 5 for n in row["metrics"].values()) and
                        isinstance(row["reason"],str) and row["reason"].strip() for row in rows))
    except (TypeError, AttributeError, KeyError, ValueError):
        return False

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--lock", type=Path, help="Verified relay version and tariff for smoke")
    parser.add_argument("--ledger", type=Path, required=True, help="Same absolute ledger path for the entire round")
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    bundle = load(args.package)
    cfg = bundle["judge_lock"] or (load(args.lock) if args.lock else None)
    if cfg is None:
        raise RuntimeError("A verified Judge revision and CNY tariff are required")
    validate_lock(cfg)
    if cfg.get("rubric_sha256", bundle["rubric_sha256"]) != bundle["rubric_sha256"]:
        raise ValueError("Scoring rubric changed")
    settings = bundle["settings"]
    if cfg.get("settings", settings) != settings:
        raise ValueError("Scoring settings changed")
    indices = [item["sample_id"] for item in bundle["requests"]]
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate packaged samples")
    for item in bundle["requests"]:
        if digest(item["messages"]) != item["payload_hash"]:
            raise ValueError("Scoring payload digest changed")
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    results = args.package.parent / "results"
    prices = cfg["prices_cny_per_million"]
    with exclusive(args.ledger.with_suffix(".lock")):
        charged, incomplete, attempts = account(args.ledger)
        if incomplete:
            raise RuntimeError("An interrupted request has an unresolved reservation. Reconcile it before continuing.")
        queue = []
        for item in bundle["requests"]:
            old = results / (item["sample_id"] + ".json")
            if old.exists():
                row = load(old)
                if row["payload_hash"] != item["payload_hash"] or row["judge_lock"] != cfg:
                    raise ValueError("Cached result belongs to a different payload or Judge")
            else:
                queue.append(item)
        projected_remaining, method = batch_estimate(queue,settings,prices,args.ledger.parent)
        if cfg["base_url"] == OFFICIAL_ENDPOINT:
            projected_remaining *= cfg.get("official_offpeak_multiplier",1)
            method = method.replace("at peak tariff", "at official off-peak tariff")
        projected = charged + projected_remaining
        print(f"{bundle['phase']}: {len(queue)} remaining, CNY {charged:.4f} accounted, "
              f"conservative estimate CNY {projected:.4f} of {CAP_CNY:.2f}; {method}", flush=True)
        with (args.ledger.parent/"api_forecasts.jsonl").open("a",encoding="utf-8") as fp:
            fp.write(json.dumps({"phase":bundle["phase"],"time":time.time(),"remaining":len(queue),
                                 "accounted_cny":charged,"projected_total_cny":projected,"method":method})+"\n")
        if projected > CAP_CNY:
            raise RuntimeError("Batch estimate exceeds the 25 CNY cap")
        if args.estimate_only or not queue:
            return
        endpoint = cfg["base_url"]
        key = key_from_process(endpoint)
        catalog = open_api(endpoint + "/models", key)
        if cfg["requested_model"] not in {row["id"] for row in catalog.get("data", [])}:
            raise RuntimeError("Authenticated relay catalog does not list the frozen Judge model")
        for item in queue:
            ident = item["sample_id"]
            final = results / (ident + ".json")
            amount = reserve(item,settings,prices)
            prefix = {"sample_id":ident,"phase":bundle["phase"],"payload_hash":item["payload_hash"]}
            for index in range(2):
                path = results / "raw" / f"{ident}.{item['payload_hash'][:12]}.{index}.json"
                if path.exists():
                    record = load(path)
                    if record["judge_lock"] != cfg or record["payload_hash"] != prefix["payload_hash"]:
                        raise ValueError("Incompatible cached Judge attempt")
                else:
                    if any(all(row.get(k)==v for k,v in prefix.items()) and row.get("attempt_index") == index
                           and row["status"] != "retry_allowed_reserve_held"
                           for row in attempts.values()):
                        raise RuntimeError("A prior response is missing from the local cache. Restore its raw file.")
                    if charged + amount > CAP_CNY:
                        raise RuntimeError("Next request would exceed the 25 CNY cap")
                    if endpoint == OFFICIAL_ENDPOINT:
                        wait_for_off_peak()
                    billing = {**prefix, "attempt_index":index, "attempt_id":uuid4().hex}
                    event(args.ledger, {**billing,"status":"reserved","budget_delta_cny":amount})
                    then = time.monotonic()
                    request_time = time.time()
                    try:
                        result = open_api(endpoint + "/chat/completions", key,
                                          {**settings,"model":cfg["requested_model"],"messages":item["messages"]})
                    except RuntimeError as exc:
                        event(args.ledger,{**billing,"status":"unknown_charge_error","budget_delta_cny":0,
                                           "error_status":str(exc)})
                        raise
                    version = result.get("model")
                    fingerprint = result.get("system_fingerprint")
                    usage = result["usage"]
                    multiplier = (cfg.get("official_offpeak_multiplier",1)
                                  if endpoint == OFFICIAL_ENDPOINT and off_peak(request_time) and off_peak(time.time()) else 1)
                    used = cost(usage,prices) * multiplier
                    choice = result["choices"][0]
                    record = {**billing,"status":"ok","api_cost_cny":used,"usage":usage,
                              "latency_s":time.monotonic()-then,"judge_lock":cfg,
                              "response":choice["message"].get("content"),"finish_reason":choice["finish_reason"],
                              "returned_model":version,"system_fingerprint":fingerprint,"request_id":result.get("id"),
                              "error_status":None,"rate_multiplier":multiplier}
                    identity_matches = (version == cfg["response_model"]
                                        and (not cfg.get("system_fingerprint") or fingerprint == cfg["system_fingerprint"]))
                    if endpoint == OFFICIAL_ENDPOINT and not fingerprint:
                        identity_matches = False
                    if not identity_matches:
                        record["error_status"] = "judge_identity_changed"
                    save(path,record)
                    settled = {**billing,"status":"ok","budget_delta_cny":used-amount}
                    event(args.ledger,settled)
                    attempts[billing["attempt_id"]] = settled
                    charged += used
                if record.get("error_status"):
                    raise RuntimeError("The relay returned a different Judge identity. Raw response retained.")
                if record["finish_reason"] != "length" and valid_scores(record["response"], item["messages"]):
                    total = sum(load(path)["api_cost_cny"] for path in (results/"raw").glob(f"{ident}.{item['payload_hash'][:12]}.*.json"))
                    save(final,{**record,"judge_attempts":index+1,"total_api_cost_cny":total})
                    print("JUDGED",bundle["phase"],ident, f"CNY {charged:.3f}", flush=True)
                    break
            else:
                raise RuntimeError(f"Invalid score for {ident}. Paid attempts retained.")

if __name__ == "__main__":
    import sys
    if os.name == "nt" and not sys.stdin.isatty() and not sys.stdout.isatty():
        import ctypes
        from ctypes import wintypes
        ids = (wintypes.DWORD * 2)()
        kernel = ctypes.windll.kernel32
        if kernel.GetConsoleProcessList(ids, len(ids)) == 1:
            kernel.GetConsoleWindow.restype = wintypes.HWND
            handle = kernel.GetConsoleWindow()
            if handle:
                ctypes.windll.user32.ShowWindowAsync.argtypes = (wintypes.HWND, ctypes.c_int)
                ctypes.windll.user32.ShowWindowAsync(handle, 0)
    main()
