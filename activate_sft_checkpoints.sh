#!/usr/bin/env bash
set -euo pipefail
cd .
exec 8>logs/checkpoint_switch.lock
flock -n 8
test -s train.py.next
test ! -e adapters/sft/adapter_model.safetensors
test ! -s logs/sft.exit
agent=$(/usr/bin/python3 - <<'PY'
import re
from pathlib import Path
root=Path.cwd()
logs=root/"logs"
launcher=int((logs/"formal_sft.pid").read_text())
proc=Path("/proc")/str(launcher)
if (proc/"cwd").resolve()!=root or b"run_sft_detached.sh" not in (proc/"cmdline").read_bytes():
 raise SystemExit("Launcher identity check failed.")
children=[int(value) for value in (proc/"task"/str(launcher)/"children").read_text().split()]
agents=[]
for pid in children:
 try:
  argv=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\x00")
 except OSError:
  continue
 if b"torch.distributed.run" in argv and argv[-3:]==[b"train.py",b"sft",b""]:
  agents.append(pid)
if len(agents)!=1:
 raise SystemExit("Unique training launcher could not be identified.")
training=(logs/"sft.log").read_text(errors="replace")
shards=re.findall(r"Loading checkpoint shards:[^\n]*?(\d+)/5",training)
if (logs/"sft_metrics.jsonl").is_file() or not shards or int(shards[-1])>=5 or re.search(r"\d+/1296|Traceback|FINAL_ADAPTER_SAVED",training):
 raise SystemExit("The running job is no longer confirmed to be in model loading; left it running.")
print(agents[0])
PY
)
stamp="$(date -u '+%Y%m%dT%H%M%SZ')"
archive="logs/attempts/sft-before-checkpoints-$stamp"
mkdir -p "$archive"
cp -p -- train.py "$archive/train.py.previous"
printf 'Switching SFT during model loading. Agent PID %s. Archive %s\n' "$agent" "$archive"
kill -TERM -- "$agent"
flock -w 180 logs/formal_sft.lock true
test ! -s logs/sft_metrics.jsonl
test ! -e adapters/sft/adapter_model.safetensors
for f in logs/sft.exit logs/sft.log logs/sft_metrics.jsonl logs/formal_sft_detached.log logs/formal_sft.pid configs/sft.json configs/sft_trainer_arguments.json; do
 if [[ -f $f ]]; then mv -- "$f" "$archive/"; fi
done
mv -- train.py.next train.py
/usr/bin/python3 - <<'PY'
from pathlib import Path
p=Path("README.md")
s=p.read_text()
old="仅最终保存 adapters/sft/，不保存中途 checkpoint。"
new="每 100 个优化器步保存可恢复的 LoRA 检查点，常态只保留最新一个（outputs/sft/checkpoint-*）；结束时另保存最终 Adapter 到 adapters/sft/。检查点包含优化器、调度器和随机数状态。重启会从最新完整检查点接续。"
if old in s:p.write_text(s.replace(old,new,1))
PY
setsid -f /bin/bash run_sft_detached.sh </dev/null > logs/formal_sft_detached.log 2>&1 8>&-
printf 'CHECKPOINT_CONFIGURATION_ACTIVATED\n'
