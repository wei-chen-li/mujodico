"""Atomic shared queue; only manages processes and jobs created by this experiment."""
import argparse, concurrent.futures, fcntl, json, os, subprocess, sys, time
from pathlib import Path


def worker(queue,root,index,device):
    lock=queue.with_suffix('.lock')
    done=queue.with_suffix('.claimed')
    while True:
        with lock.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            jobs=[json.loads(l) for l in queue.read_text().splitlines() if l.strip()]
            claimed=set(done.read_text().splitlines()) if done.exists() else set()
            job=next((j for j in jobs if j['id'] not in claimed),None)
            if job is not None:
                with done.open('a') as f:
                    f.write(job['id']+'\n')
        if job is None:
            return
        log=root/'results'/'logs'/(job['id']+'.log')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',IPPAS_EXPORT='',
                 XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_MEM_FRACTION='.8',
                 JAX_PLATFORMS=('cuda,cpu' if device=='cuda' else device))
        env.update(job.get('env',{}))
        # Bound XLA CPU worker pools to this process's allotted cores.
        cpus=sorted(os.sched_getaffinity(0)); slots=int(os.environ.get('GENERAL_WORKERS','1'))
        own=cpus[index::slots] or cpus[:1]
        driver={'existing':'launch_existing.py','composed':'run_composed.py'}.get(job.get('kind'),'run_general.py')
        command=['taskset','-c',','.join(map(str,own)),sys.executable,str(root/'scripts'/driver),*job['args']]
        print('START',job['id'],os.environ.get('SLURM_JOB_ID'),flush=True)
        start=time.time()
        with log.open('w') as f:
            result=subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
        with (root/'results'/'finished.jsonl').open('a') as f:
            f.write(json.dumps(dict(id=job['id'],exit_code=result.returncode,
                                    elapsed=time.time()-start,job=os.environ.get('SLURM_JOB_ID')))+'\n')
        print('FINISH',job['id'],result.returncode,round(time.time()-start),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('queue',type=Path)
    p.add_argument('--workers',type=int,default=4); p.add_argument('--device',default='cpu')
    a=p.parse_args(); root=Path(__file__).resolve().parents[1]
    os.environ['GENERAL_WORKERS']=str(a.workers)
    if a.device=='cuda':
        preflight=dict(os.environ,JAX_PLATFORMS='cuda,cpu')
        subprocess.run([sys.executable,'-c',
                        'import jax; d=jax.devices(); print("GPU_PREFLIGHT",d,flush=True); assert d[0].platform=="gpu"'],
                       env=preflight,check=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        futures=[pool.submit(worker,a.queue,root,i,a.device) for i in range(a.workers)]
        for future in futures:
            future.result()
