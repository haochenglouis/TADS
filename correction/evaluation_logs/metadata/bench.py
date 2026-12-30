import json, sys, os, math, time, subprocess, csv, hashlib
from pathlib import Path
from prepare import root, jobs

settings={
    'bbh':['--use_vllm','--temperature','0'],
    'tydiqa':['--n_shot','1','--max_context_length','512','--use_vllm'],
    'mmlu':['--ntrain','0','--eval_batch_size','32'],
    'truthfulqa':['--metrics','truth','info','mc','--preset','qa','--eval_batch_size','4',
                  '--hf_truth_model_name_or_path','allenai/truthfulqa-truth-judge-llama2-7B',
                  '--hf_info_model_name_or_path','allenai/truthfulqa-info-judge-llama2-7B'],
    'gsm':['--n_shot','8','--use_vllm'],
}
fields={'mmlu':['average_acc'],'bbh':['average_exact_match'],'gsm':['exact_match'],
        'truthfulqa':['truth-info acc','MC1','MC2','truth acc','info acc'],
        'tydiqa':['average.f1','average.exact_match','average.recall']}
counts={'mmlu':11250,'bbh':5210,'gsm':1056,'truthfulqa':632,'tydiqa':4062}

def put(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)

def check(folder,bench):
    metrics=json.loads((folder/'metrics.json').read_text())
    values={}
    for field in fields[bench]:
        v=metrics
        for part in field.split('.'):
            v=v[part]
        assert math.isfinite(v) and 0<=v<=(100 if bench=='tydiqa' else 1), (field,v)
        values[bench+'.'+field]=v
    if bench in ('mmlu','truthfulqa'):
        files=list(folder.glob('*.csv')) if bench=='mmlu' else [folder/'predictions.csv']
        assert len(files)==(57 if bench=='mmlu' else 1)
        total=sum(sum(1 for row in csv.reader(p.open(newline='')))-1 for p in files)
    else:
        files=list((folder/'predictions').glob('*.jsonl')) if bench=='bbh' else list(folder.glob('*predictions.jsonl'))
        assert len(files)==(27 if bench=='bbh' else 1), len(files)
        total=sum(1 for p in files for line in p.open() if json.loads(line))
    if total!=counts[bench]:
        raise ValueError(f'{total} predictions vs {counts[bench]} expected')
    return values

def evaluate(key,model,bench,gpu):
    target=root/'results'/key/bench
    target.mkdir(parents=True,exist_ok=True)
    if (target/'complete.json').exists():
        return check(target,bench)
    model=str(model)
    cmd=[sys.executable,'-m',f'eval.{bench}.run_eval','--model_name_or_path',model,
         '--tokenizer_name_or_path',model,'--data_dir',str(root/'data'/bench),'--save_dir',str(target)]+settings[bench]
    log=target/'eval.log'
    start=time.time()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if bench in ("gsm","tydiqa","bbh"):
        cards=subprocess.check_output(["nvidia-smi","-i","3,4,5,6,7","--query-gpu=index,uuid","--format=csv,noheader"], text=True)
        mapping={uid.strip():idx.strip() for idx,uid in (line.split(",") for line in cards.splitlines())}
        env["CUDA_VISIBLE_DEVICES"]=mapping[gpu]
    config = target / 'eval_config.json'
    put(config, dict(benchmark=bench, arguments=cmd[3:]))
    with log.open('w') as stream, config.open('rb') as params:
        print(json.dumps(cmd),file=stream,flush=True)
        proc = subprocess.Popen([sys.executable, 'ds2_eval.py'], cwd=root/'source',
                                env=env, stdin=params, stdout=stream, stderr=subprocess.STDOUT)
        put(target/'owner.json',dict(pid=proc.pid,start=start,gpu=gpu,command=cmd))
        code=proc.wait()
    if code or 'Use empty string as the completion.' in log.read_text(errors='replace'):
        raise RuntimeError(f'exit={code}, check {log}')
    values=check(target,bench)
    put(target/'complete.json',dict(scores=values,seconds=time.time()-start,gpu=gpu,rows=counts[bench],
        command=cmd,finished=time.time(),model=json.loads((Path(model)/'ready.json').read_text())))
    return values
