import os,time,uuid
from datetime import datetime,timedelta,timezone
from filelock import FileLock
from common import ROOT,append,readj,readl

class BudgetLimit(RuntimeError):
    """A request was refused before it was sent."""

def is_safe_offpeak(now=None):
    china_tz=timezone(timedelta(hours=8))
    local=now.astimezone(china_tz) if now else datetime.now(china_tz)
    minute=local.hour*60+local.minute
    # A five-minute buffer exceeds the configured request timeout.
    return minute>=18*60+5 or minute<8*60+55

class BudgetAPI:
    def __init__(self):
        from openai import OpenAI
        self.cfg=readj(ROOT/"configs/api.json")
        key=os.environ.get("DEEPSEEK_API_KEY","")
        if not key:
            raise RuntimeError("Set DEEPSEEK_API_KEY in your shell; never commit it.")
        self.client=OpenAI(api_key=key,base_url=self.cfg["base_url"],max_retries=0,timeout=120)

    def call(self,model,messages,max_tokens=512,purpose="unspecified",json_mode=False):
        prices=self.cfg["prices_cny_per_million"].get(model,{})
        if any(not isinstance(prices.get(name),(int,float)) or prices[name]<0 for name in ("input_miss","output")):
            raise RuntimeError("Configure verified CNY API prices before making paid calls.")
        ledger=ROOT/"logs/api_costs.jsonl"
        lock=ROOT/"logs/api.lock"
        with FileLock(str(lock),timeout=180):
            offpeak=is_safe_offpeak()
            if not offpeak and os.environ.get("FINANCE_API_OFFPEAK_ONLY")=="1":
                raise BudgetLimit("Official off-peak rate required. Retry in the configured overnight window.")
            multiplier=self.cfg.get("offpeak_discount",1) if offpeak else 1
            start=time.perf_counter()
            attempt_id=uuid.uuid4().hex
            rows=readl(ledger)
            spent=sum(row["charged_or_reserved_cny"] for row in rows)
            upper_input=sum(len(msg["content"].encode("utf-8"))+32 for msg in messages)+128
            reserve=(upper_input*prices["input_miss"]+max_tokens*prices["output"])*multiplier/1e6
            stop_at=min(self.cfg["stop_at_cny"],float(os.environ.get("FINANCE_API_STOP_AT_CNY",self.cfg["stop_at_cny"])))
            if spent+reserve>stop_at:
                raise BudgetLimit(f"API billing guard: {spent:.4f} CNY accounted, {reserve:.4f} CNY reserved for next call, limit {stop_at:.4f} CNY.")
            billing={"attempt_id":attempt_id,"purpose":purpose,"requested_model":model,"rate_period":"offpeak" if offpeak else "peak"}
            append(ledger,{**billing,"status":"reserved","charged_or_reserved_cny":reserve,"time":time.time()})
            args=dict(model=model,messages=messages,max_tokens=max_tokens,temperature=0,extra_body={"thinking":{"type":"disabled"}})
            if json_mode:
                args["response_format"]={"type":"json_object"}
            try:
                result=self.client.chat.completions.create(**args)
            except Exception as exc:
                append(ledger,{**billing,"status":"unknown_charge_error","error_type":type(exc).__name__,"charged_or_reserved_cny":0,"time":time.time()})
                raise RuntimeError(f"API failed: {type(exc).__name__}; retained budget reservation.") from None
            usage=result.usage.model_dump()
            actual_prompt=usage["prompt_tokens"]
            cache_hit=min(actual_prompt,max(0,usage.get("prompt_cache_hit_tokens") or 0))
            calculated=(cache_hit*prices.get("input_hit",prices["input_miss"])+(actual_prompt-cache_hit)*prices["input_miss"]+usage["completion_tokens"]*prices["output"])*multiplier/1e6
            latency=time.perf_counter()-start
            record={**billing,"returned_model":result.model,"request_id":result.id,"usage":usage,"charged_or_reserved_cny":calculated-reserve,"estimated_request_cost_cny":calculated,"status":"ok","time":time.time(),"latency_s":latency}
            append(ledger,record)
            answer=result.choices[0]
            return {"response":answer.message.content or "","latency_s":latency,"prompt_tokens":actual_prompt,"completion_tokens":usage["completion_tokens"],"finish_reason":answer.finish_reason,"truncated":answer.finish_reason=="length","requested_model":model,"returned_model":result.model}
