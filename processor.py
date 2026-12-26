from pathlib import Path
import subprocess,json
name='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
def get(url):
    return subprocess.check_output(['curl.exe','-fsSL','--retry','5','--retry-all-errors',url])
base=Path('data/vlm')
base.mkdir(parents=True,exist_ok=True)
for row in json.loads(get('https://huggingface.co/api/models/'+name))['siblings']:
    key=row['rfilename']
    if '/' not in key and key.endswith(('.txt','.json','.jinja')):
        print(key,flush=True)
        (base/key).write_bytes(get('https://huggingface.co/'+name+'/resolve/main/'+key))
