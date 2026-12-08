"""Continue the official scoring pipeline from server artefacts via SFTP.

This runs on the trusted API client. SSH and API credentials are supplied in
process environment variables. Only anonymous panels leave the experiment host.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time

import paramiko

SERVER_DIR = PurePosixPath(os.environ.get("FINANCE_EXPERIMENT_SSH_DIR") or "qwen25_7b_instruct")
SERVER_HOST = os.environ.get("FINANCE_EXPERIMENT_SSH_HOST")
SERVER_PORT = int(os.environ.get("FINANCE_EXPERIMENT_SSH_PORT") or "22")
SERVER_PY = "../.venv/bin/python"
BASE_CMD = f'cd {shlex.quote(str(SERVER_DIR))} && export PYTHONPATH="$PWD:$PWD/inference_optimizations" && '

@contextmanager
def connect():
    if not SERVER_HOST:
        raise ValueError("Set FINANCE_EXPERIMENT_SSH_HOST before connecting")
    while True:
        client = paramiko.SSHClient()
        client.load_system_host_keys(str(Path.home()/".ssh/known_hosts"))
        try:
            client.connect(SERVER_HOST,port=SERVER_PORT,username=os.environ["FINANCE_EXPERIMENT_SSH_USER"],
                           password=os.environ.get("FINANCE_EXPERIMENT_SSH_PASSWORD"),
                           allow_agent=True,look_for_keys=True,timeout=15,banner_timeout=15,auth_timeout=15)
            sftp = client.open_sftp()
            break
        except (OSError, EOFError) as exc:
            client.close()
            print(f"SSH temporarily unavailable ({type(exc).__name__}); reconnecting in 30s",flush=True)
            time.sleep(30)
    try:
        with sftp:
            yield client,sftp
    finally:
        client.close()


def command(client, code):
    _, out, err = client.exec_command(BASE_CMD+code,timeout=90)
    stdout = out.read().decode("utf-8","replace").strip()
    stderr = err.read().decode("utf-8","replace").strip()
    if out.channel.recv_exit_status():
        raise RuntimeError(f"Server command failed: {stderr or stdout}")
    return stdout

def exists(sftp,path):
    try:
        sftp.stat(str(path))
        return True
    except FileNotFoundError:
        return False

def exchange(phase):
    return SERVER_DIR/"inference_optimizations"/"outputs"/phase/"judge_exchange"

def output_ready(sftp,phase):
    return exists(sftp,exchange(phase)/"requests.json")

def upload(sftp, src, dest):
    target = str(dest)
    temp = target + ".sync"
    sftp.put(str(src),temp)
    sftp.chmod(temp,0o600)
    sftp.posix_rename(temp,target)

def ensure_dir(sftp,path):
    if not exists(sftp,path):
        sftp.mkdir(str(path),mode=0o700)

def wait_for_panel(phase):
    last = time.monotonic() - 900
    while True:
        with connect() as (client,sftp):
            if output_ready(sftp,phase):
                return
            if phase == "smoke":
                active = command(client,"ps -eo args=").splitlines()
                if not any(line.strip().endswith("judge_exchange.py prepare smoke")
                           or line.strip().endswith("run_inference.py smoke") for line in active):
                    log = command(client,"tail -c 2400 logs/smoke_pipeline.log logs/sft_smoke.log logs/dpo_smoke.log 2>/dev/null || true")
                    raise RuntimeError(f"Smoke panel not exported and the server job ended. Log: {log}")
            elif phase == "pilot":
                active = command(client,"ps -C bash -o args=").splitlines()
                if not any(line.strip()=="bash ./run_formal_initial.sh" for line in active):
                    log = command(client,"tail -c 2000 logs/formal_initial.log logs/sft.log logs/dpo.log 2>/dev/null || true")
                    raise RuntimeError(f"Pilot not exported and initial server job ended. Last log: {log}")
            else:
                marker = SERVER_DIR/"logs"/f"{phase}.exit"
                if exists(sftp,marker):
                    with sftp.open(str(marker),"r") as fp:
                        status=fp.read().decode().strip()
                    log = command(client,f"tail -c 2500 logs/{phase}.log")
                    raise RuntimeError(f"Server phase {phase} exited {status} before export. Log: {log}")
            if time.monotonic() - last > 600:
                print(f"Waiting for {phase} panel; server job active",flush=True)
                last = time.monotonic()
        time.sleep(50)

def launch(phase):
    with connect() as (client,sftp):
        if output_ready(sftp,phase):
            return
        pid = command(client,f"cat logs/{phase}.pid 2>/dev/null || true")
        if pid.isdigit() and command(client,f"kill -0 {pid} 2>/dev/null && echo active || true") == "active":
            return
        marker = SERVER_DIR/"logs"/f"{phase}.exit"
        if exists(sftp,marker):
            raise RuntimeError(f"Review logs/{phase}.log before restarting the stopped phase")
        job = f'{SERVER_PY} -u queued_inference.py {phase} && {SERVER_PY} -u judge_exchange.py prepare {phase}; code=$?; echo "$code" > logs/{phase}.exit; exit "$code"'
        command(client,f'( nohup bash -c {shlex.quote(job)} </dev/null >> logs/{phase}.log 2>&1 & echo $! > logs/{phase}.pid )')
        print(f"Started server phase {phase}",flush=True)

def evaluate(phase, root):
    folder = root/phase
    folder.mkdir(parents=True,exist_ok=True)
    with connect() as (client,sftp):
        scored = exchange(phase).parent/"judge.jsonl"
        if exists(sftp,scored):
            print(f"Already imported {phase}",flush=True)
            return
        sftp.get(str(exchange(phase)/"requests.json"),str(folder/"requests.json"))
    local_ledger = root/"api_costs.jsonl"
    try:
        args = [sys.executable,str(root/"judge_client.py"),str(folder/"requests.json"),"--ledger",str(local_ledger)]
        if phase == "smoke":
            package = json.loads((folder/"requests.json").read_text(encoding="utf-8"))
            candidates = json.loads(package["requests"][0]["messages"][-1]["content"])["candidates"]
            if len(package["requests"]) != 1 or len(candidates) != 7 or any(not r["response"].strip() for r in candidates):
                raise RuntimeError("The smoke panel needs seven nonempty independently generated candidates")
            args.extend(["--lock",str(root/"judge_config.json")])
        subprocess.run(args,check=True,stdin=subprocess.DEVNULL)
    finally:
        with connect() as (_,sftp):
            results=folder/"results"
            for name in ("api_costs.jsonl","api_forecasts.jsonl"):
                path = root/name
                if path.is_file():
                    upload(sftp,path,SERVER_DIR/"logs"/name)
            if results.is_dir():
                ensure_dir(sftp,exchange(phase)/"results")
                ensure_dir(sftp,exchange(phase)/"results"/"raw")
                for path in sorted(results.rglob("*.json")):
                    upload(sftp,path,exchange(phase)/"results"/path.relative_to(results).as_posix())
    with connect() as (client,_):
        print(command(client,f"{SERVER_PY} -u judge_exchange.py restore {phase}"),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client_dir",type=Path)
    args=parser.parse_args()
    root=args.client_dir
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("Set DEEPSEEK_API_KEY on the trusted local API client")
    owner=root/"coordinator.lock"
    handle=os.open(owner,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(handle,str(os.getpid()).encode())
        wait_for_panel("smoke")
        evaluate("smoke",root)
        with connect() as (client,sftp):
            processes = command(client,"ps -C bash -o args=").splitlines()
            if not output_ready(sftp,"pilot") and not any(line.strip()=="bash ./run_formal_initial.sh" for line in processes):
                log = SERVER_DIR/"logs/formal_initial.log"
                if exists(sftp,log):
                    raise RuntimeError("The initial formal job has stopped. Review the server log before resuming.")
                command(client,"setsid -f bash -c 'exec bash ./run_formal_initial.sh' </dev/null > logs/formal_initial.log 2>&1")
                print("FORMAL_INITIAL_LAUNCH",flush=True)
        wait_for_panel("pilot")
        evaluate("pilot",root)
        with connect() as (client,sftp):
            print(command(client,f"{SERVER_PY} -u inference_optimizations/score.py select"),flush=True)
            plan=SERVER_DIR/"inference_optimizations"/"configs"/"combo_candidate.json"
            with sftp.open(str(plan),"r") as fp:
                options=json.load(fp)
        if len(options["eligible"]) >= 2:
            launch("confirm")
            wait_for_panel("confirm")
            evaluate("confirm",root)
        with connect() as (client,_):
            print(command(client,f"{SERVER_PY} -u inference_optimizations/score.py freeze"),flush=True)
        launch("formal")
        wait_for_panel("formal")
        evaluate("formal",root)
        with connect() as (client,_):
            print(command(client,f"{SERVER_PY} -u report.py"),flush=True)
    finally:
        os.close(handle)
        owner.unlink()

if __name__=="__main__":
    main()
