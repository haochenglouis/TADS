import os,sys,time,fcntl,subprocess,traceback,shutil,json,threading
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from prepare import root,jobs,prepare
from bench import evaluate,settings,put,check

def event(kind,*args):
    print(time.strftime('%FT%T%z'),kind,*args,flush=True)

def devices():
    info=subprocess.check_output(['nvidia-smi','-i','3,4,5,6,7','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    ids={int(i):uuid.strip() for i,uuid in (line.split(',') for line in info.splitlines())}
    assert sorted(ids)==[3,4,5,6,7] and len(set(ids.values()))==5
    return ids

def completed(key,b):
    return (root/'results'/key/b/'complete.json').is_file()

def execute():
    lock=(root.parent.parent/'modelscope_train_gpu4567.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids=devices()
    gpu3_lock=(root.parent.parent/'modelscope_eval_gpu3.lock').open('a')
    fcntl.flock(gpu3_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    put(root/'owner.json',dict(pid=os.getpid(),start=time.time(),ticks=open('/proc/self/stat').read().split()[21],devices=ids))
    work={key:[b for b in settings if not completed(key,b)] for key in jobs}
    pending=[k for k,v in work.items() if v]
    # Use already-merged weights first and start a full five-benchmark set when available.
    pending.sort(key=lambda k: (not (root/'merged'/k/'ready.json').is_file(), -len(work[k])))
    active={}
    merging={}
    ready={}
    failed={}
    running=set()
    done_count=sum(len(settings)-len(v) for v in work.values())
    def snapshot():
        put(root/'status.json',dict(time=time.time(),pid=os.getpid(),total=len(jobs)*len(settings),
            completed=done_count,active={g:[k,b] for k,b,g in active.values()},
            merging=list(merging.values()),ready=list(ready),errors=failed,
            status='running' if pending or ready or active or merging else ('failed' if failed else 'completed')))
    with ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(len(ids)) as gpus:
        while pending or active or merging or ready:
            for key in list(ready):
                if work[key] or key in running:
                    continue
                folder=ready.pop(key)
                if all(completed(key,b) for b in settings):
                    assert folder.parent==root/'merged' and not folder.is_symlink() and key in jobs
                    shutil.copyfile(folder/'ready.json',root/'results'/key/'model.json')
                    shutil.rmtree(folder)
                    event('MODEL_COMPLETE',key)
            while pending and len(merging)<2 and len(merging)+len(ready)<len(ids):
                key=pending.pop(0)
                event('PREPARE',key)
                merging[cpu.submit(prepare,key)]=key
            free=[g for g in ids if g not in {a[2] for a in active.values()}]
            if free and ready:
                occupied=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).split())
                memory = subprocess.check_output(['nvidia-smi','-i','3,4,5,6,7','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
                used = {int(line.split(',')[0]):int(line.split(',')[1]) for line in memory.splitlines()}
                for g in free:
                    if ids[g] in occupied or used[g] > 512:
                        continue
                    # Prefer distinct benchmarks across cards. Backfill from another
                    # checkpoint whenever the remaining work is concentrated in one set.
                    busy_benches = {item[1] for item in active.values()}
                    choice = next(((k, b) for k in ready for b in work[k] if b not in busy_benches), None)
                    if choice is None:
                        choice = next(((k, work[k][0]) for k in ready if work[k]), None)
                    if choice is None:
                        break
                    key, b = choice
                    work[key].remove(b)
                    event('START',key,b,g)
                    running.add(key)
                    active[gpus.submit(evaluate,key,ready[key],b,ids[g])]=(key,b,g)
            snapshot()
            futures=list(active)+list(merging)
            if not futures:
                if ready:
                    time.sleep(15)
                continue
            finished,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
            for future in finished:
                if future in merging:
                    key=merging.pop(future)
                    try:
                        ready[key]=future.result()
                        event('READY',key)
                    except Exception as exc:
                        failed[key+'/merge']=str(exc)
                        traceback.print_exc()
                    continue
                key,b,g=active.pop(future)
                if not any(a[0]==key for a in active.values()):
                    running.discard(key)
                try:
                    metrics=future.result()
                    done_count+=1
                    event('DONE',key,b,g,metrics)
                except Exception as exc:
                    failed[key+'/'+b]=str(exc)
                    event('ERROR',key,b,g,str(exc))
                    traceback.print_exc()
                snapshot()
            if len(failed)>=4 and not done_count:
                raise RuntimeError('Check first four jobs before dispatching further work')
    snapshot()
    event('END',done_count,len(failed))

if __name__=='__main__':
    execute()
