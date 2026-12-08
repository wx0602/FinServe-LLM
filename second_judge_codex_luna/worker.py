"""Execute independent Codex Judge sessions and upload their artifacts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import threading
import tempfile
import time
from datetime import datetime, timezone
from urllib.request import getproxies

from paramiko import SSHClient

MODEL="gpt-5.6-luna"
EFFORT="low"
METRICS={"Correctness","Relevance","Completeness","Context Understanding","Service Quality"}
REMOTE=PurePosixPath(os.environ.get("FINANCE_EXPERIMENT_SSH_DIR", "second_judge_codex_luna"))
COHORTS=("qwen3_8b","qwen3_1_7b","qwen25_7b_instruct","llama31_8b_instruct")
STOP=threading.Event()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,mode="w",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False)
    Path(f.name).replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


@contextmanager
def connect():
    while not STOP.is_set():
        c=SSHClient()
        c.load_system_host_keys(str(Path.home()/".ssh/known_hosts"))
        try:
            c.connect(os.environ["FINANCE_EXPERIMENT_SSH_HOST"],
                      port=int(os.environ.get("FINANCE_EXPERIMENT_SSH_PORT","22")),
                      username=os.environ["FINANCE_EXPERIMENT_SSH_USER"],
                      password=os.environ.get("FINANCE_EXPERIMENT_SSH_PASSWORD"),
                      allow_agent=True,look_for_keys=True,timeout=15,banner_timeout=15,auth_timeout=15)
            s=c.open_sftp()
            break
        except (OSError, EOFError) as e:
            c.close()
            print("SSH reconnect",type(e).__name__,flush=True)
            STOP.wait(25)
    else:
        raise InterruptedError("Another Judge worker stopped")
    try:
        with s:
            yield c,s
    finally:
        c.close()


def command(client, action, cohort):
    cmd=f"cd {shlex.quote(str(REMOTE))} && ../.venv/bin/python -u prepare.py {action} {cohort}"
    _,out,err=client.exec_command(cmd,timeout=40)
    response=out.read().decode("utf-8","replace").strip()
    error=err.read().decode("utf-8","replace").strip()
    if out.channel.recv_exit_status():
        raise RuntimeError(error or response)
    return response


def wait_package(root, cohort):
    remote=REMOTE/cohort/"requests.json"
    local=root/cohort/"requests.json"
    local.parent.mkdir(parents=True,exist_ok=True)
    while not STOP.is_set():
        with connect() as (client,sftp):
            message=command(client,"prepare",cohort)
            if message.startswith("READY"):
                partial=local.with_suffix(".part")
                sftp.get(str(remote),str(partial))
                partial.replace(local)
                return read(local)
            print(message,flush=True)
        STOP.wait(50)
    raise InterruptedError("Another Judge worker stopped")


def codex_run(root, schema, rubric, payload):
    blind=root.parent/"blind_workspace"
    blind.mkdir(exist_ok=True)
    cmd=[os.environ.get("FINANCE_CODEX_EXE") or shutil.which("codex") or "codex","exec","--model",MODEL,"--ephemeral","--sandbox","read-only",
         "--skip-git-repo-check","--ignore-user-config","--cd",str(blind),"--json",
         "--output-schema",str(schema),"--enable","respect_system_proxy",
         "-c",f'model_reasoning_effort="{EFFORT}"',"-"]
    env={k:v for k,v in os.environ.items() if k not in
         {"DEEPSEEK_API_KEY","OPENAI_API_KEY","FINANCE_RELAY_API_KEY","FINANCE_EXPERIMENT_SSH_PASSWORD"}}
    proxy = getproxies()
    for scheme in ("http","https"):
        if proxy.get(scheme):
            env[scheme.upper()+"_PROXY"] = proxy[scheme]
    text=rubric+"\n\n"+json.dumps(payload,ensure_ascii=False)
    result=subprocess.run(cmd,input=text,encoding="utf-8",errors="replace",capture_output=True,cwd=blind,
                          env=env,creationflags=subprocess.CREATE_NO_WINDOW,timeout=240)
    return {"stdout":result.stdout,"stderr":result.stderr,"returncode":result.returncode}


def validate(raw, payload):
    events=[]
    for line in raw["stdout"].splitlines():
        try:
            item=json.loads(line)
        except ValueError:
            continue
        events.append(item)
    items=[e.get("item",{}) for e in events if e.get("type")=="item.completed"]
    final=[i.get("text") for i in items if i.get("type")=="agent_message"]
    done=[e for e in events if e.get("type")=="turn.completed"]
    if raw["returncode"] or not final or not done:
        errors=[str(e.get("message") or e.get("error")) for e in events if e.get("type") in ("error","turn.failed")]
        detail=errors[-1] if errors else raw["stderr"][-600:]
        raise RuntimeError(f"Codex did not complete the turn. {detail}")
    if any(i.get("type") in ("command_execution","mcp_tool_call","web_search","file_change") for i in items):
        raise RuntimeError("The isolated judge used an external tool")
    if "falling back to default model" in raw["stderr"].lower():
        raise RuntimeError("The CLI reported a model fallback")
    result=json.loads(final[-1])["scores"]
    ids={a["candidate_id"] for a in payload["candidates"]}
    if not isinstance(result,list) or {r["candidate_id"] for r in result}!=ids or len(result)!=len(ids):
        raise ValueError("Returned candidate IDs differ from the anonymous panel")
    for grade in result:
        m=grade["metrics"]
        if set(m)!=METRICS or any(type(x) is not int or not 1<=x<=5 for x in m.values()):
            raise ValueError("Invalid dimension scores")
        if not isinstance(grade["reason"],str) or not grade["reason"].strip():
            raise ValueError("Missing scoring rationale")
    threads=[e["thread_id"] for e in events if e.get("type")=="thread.started"]
    return result,done[-1].get("usage"),threads[-1] if threads else None


def upload(root, cohort, ident):
    with connect() as (_,sftp):
        for subdir in ("results","raw"):
            parent=REMOTE/cohort/subdir
            try:
                sftp.stat(str(parent))
            except FileNotFoundError:
                sftp.mkdir(str(parent),mode=0o700)
            src=root/cohort/subdir/(ident+".json")
            target=str(parent/(ident+".json"))
            sftp.put(str(src),target+".part")
            sftp.chmod(target+".part",0o600)
            sftp.posix_rename(target+".part",target)


def run_with_timeout_recovery(root, cohort, case, rubric):
    ident = case["sample_id"]
    failure_dir = root/cohort/"timed_out_attempts"/ident
    previously_tried = list(failure_dir.glob("*.json"))
    for attempt in range(len(previously_tried), 2):
        try:
            return codex_run(root,root/"schema.json",rubric,case["payload"])
        except subprocess.TimeoutExpired as exc:
            def text(value):
                return value.decode("utf-8","replace") if isinstance(value,bytes) else (value or "")
            raw = {"stdout":text(exc.stdout),"stderr":text(exc.stderr),"returncode":124,
                   "payload_hash":case["payload_hash"],"requested_model":MODEL,
                   "completed_at":datetime.now(timezone.utc).isoformat()}
            write(failure_dir/f"{attempt+1}.json",raw)
            if any('"turn.completed"' in line for line in raw["stdout"].splitlines()):
                raw["returncode"] = 0
                validate(raw,case["payload"])
                return raw
            print("TIMEOUT",cohort,ident,attempt+1,flush=True)
    raise RuntimeError(f"Two timed-out attempts retained for {ident}")


def grade(root, cohort):
    package=wait_package(root,cohort)
    if package["model"]!=MODEL or package["reasoning_effort"]!=EFFORT or len(package["samples"])!=371:
        raise ValueError("Invalid model or case design")
    samples=package["samples"]
    if len({x["sample_id"] for x in samples})!=len(samples):
        raise ValueError("Duplicate case")
    for index, case in enumerate(samples,1):
        if STOP.is_set():
            return
        ident,payload,fingerprint=(case[k] for k in ("sample_id","payload","payload_hash"))
        if set(payload)!={"history","reference","candidates"} or any(
            set(c)!={"candidate_id","response"} for c in payload["candidates"]
        ):
            raise ValueError("Unexpected input fields in a blind panel")
        if digest({"rubric":package["rubric"],"payload":payload})!=fingerprint:
            raise ValueError("Frozen judge input changed")
        output=root/cohort/"results"/(ident+".json")
        archive=root/cohort/"raw"/(ident+".json")
        if output.is_file():
            result=read(output)
            if result["payload_hash"]!=fingerprint or result["requested_model"]!=MODEL:
                raise ValueError("Cached score came from a different input or model")
        else:
            if archive.is_file():
                raw=read(archive)
                if raw["payload_hash"]!=fingerprint:
                    raise ValueError("Cached attempt came from a different input")
            else:
                started=time.monotonic()
                raw=run_with_timeout_recovery(root,cohort,case,package["rubric"])
                raw.update({"payload_hash":fingerprint,"requested_model":MODEL,"latency_s":time.monotonic()-started,
                            "completed_at":datetime.now(timezone.utc).isoformat()})
                write(archive,raw)
            scores,usage,thread=validate(raw,payload)
            write(output,{"sample_id":ident,"payload_hash":fingerprint,"requested_model":MODEL,
                          "reasoning_effort":EFFORT,"usage":usage,"thread_id":thread,
                          "latency_s":raw["latency_s"],"scores":scores})
        upload(root,cohort,ident)
        if index==1 or index%10==0 or index==len(samples):
            print("JUDGED",cohort,index,len(samples),flush=True)
    with connect() as (client,_):
        print(command(client,"finalize",cohort),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    lock=args.root/"coordinator.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode())
        with ThreadPoolExecutor(max_workers=len(COHORTS)) as pool:
            def guarded(cohort):
                try:
                    grade(args.root,cohort)
                except Exception as exc:
                    reason = str(exc).lower()
                    if any(token in reason for token in ("usage limit","usage_limit","quota","not supported when using codex","authentication failed")):
                        STOP.set()
                    raise
            tasks={cohort:pool.submit(guarded,cohort) for cohort in COHORTS}
            error=None
            for cohort,task in tasks.items():
                try:
                    task.result()
                except Exception as exc:
                    print("STOPPED",cohort,type(exc).__name__,str(exc),flush=True)
                    error=exc
            if error is not None:
                raise SystemExit(1)
    finally:
        os.close(fd)
        lock.unlink()


if __name__=="__main__":
    main()
