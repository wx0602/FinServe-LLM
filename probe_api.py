"""List available model IDs without a generation request. No key is printed."""
import os,json
from openai import OpenAI
from common import ROOT,readj,writej
cfg=readj(ROOT/"configs/api.json")
client=OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],base_url=cfg["base_url"],max_retries=0)
models=client.models.list().model_dump()
writej(ROOT/"logs/api_available_models.json",models)
print(json.dumps(models,ensure_ascii=False,indent=2))
