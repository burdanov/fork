"""Exact left-edge search for M(13) >= 675. Default: audit without CUDA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time

from centers import ROOT, examples, passes
from check_two_joint import fork_cuda as cuda


PERIODS, GAPS = zip(*[(q, 2*i) for q,i in passes(13)])
FIXED = (0,1,7,10,15)
EARLY = FIXED+(2,)  # choose 11 before packing, leaving at most 188 holes
WIDE = [j for j,q in enumerate(PERIODS) if q in (67,71,73,79)]
SMALL = [j for j,q in enumerate(PERIODS)
         if j not in EARLY and j not in WIDE and q not in (55,65,77)]
SMALL.extend(PERIODS.index(q) for q in (55,65,77))


def visible(q, base, phase):
    """Both teeth must contribute relative to the designated prime."""
    p = 7 if q == 77 else 5
    gap = 2*((q+1)//6)
    return all((a-base)%p not in (0,2) for a in (phase,phase+gap))


class Problem:
    fixed = FIXED
    small = SMALL
    control_keys = (3,4,5,6,8,9)

    def __init__(self,length):
        self.length = length
        self.allowed = [[a for a in range(q) if (-1-a)%q not in (0,g)]
                        for q,g in zip(PERIODS,GAPS)]
        self.hits = [{a:cuda.hits(length,q,g,a) for a in domain}
                     for q,g,domain in zip(PERIODS,GAPS,self.allowed)]
        self.rows = cuda.canonical_roots(length,FIXED,self.allowed,self.hits)[::-1]

    def options(self,prefix):
        result = self.allowed.copy()
        for q in (55,65,77):
            j = PERIODS.index(q)
            base = prefix[1 if q==77 else 0]
            result[j] = [a for a in self.allowed[j] if visible(q,base,a)]
        return result

    def children(self,index):
        holes,prefix = self.rows[index]
        return [(holes & ~self.hits[2][b],prefix+(b,)) for b in self.allowed[2]]

    def check(self,index,row):
        if (len(row)!=26 or tuple(row[j] for j in self.fixed)!=self.rows[index][1] or
                not cuda.valid_cover(row,self.length,PERIODS,GAPS,"left")):
            raise ValueError(f"invalid witness for root {index}")

    def control(self):
        length,v = examples()[13]
        if length!=self.length:
            raise ValueError("the control requires the length-674 witness")
        if (v[7]-v[0])%5 == 3:
            v = [(length-1-g-a)%q for q,g,a in zip(PERIODS,GAPS,v)]
        pref = tuple(v[i] for i in self.fixed)
        index = next(j for j,(_,p) in enumerate(self.rows) if p==pref)
        self.check(index,v)
        if not all(a in dom for a,dom in zip(v,self.options(pref))):
            raise ValueError("the witness has a noncanonical phase")
        return index,v

    def root_bytes(self):
        return "".join(f"{self.length} {i} " + " ".join(map(str,pref)) + "\n"
                       for i,(_,pref) in enumerate(self.rows)).encode()

    def audit(self):
        # Exhaustively test dominance over one full common period of p and q.
        # This normalization precedes the choice of a free left edge.
        for q in (55,65,77):
            p = 7 if q==77 else 5
            g = GAPS[PERIODS.index(q)]
            prime = cuda.hits(q,p,2,0)
            covers = [prime | cuda.hits(q,q,g,a) for a in range(q)]
            for old in covers:
                if not any(old & ~new == 0 and visible(q,0,a) for a,new in enumerate(covers)):
                    raise ValueError(f"dominance failed at {q}")
        if len(self.rows)!=15132 or len({p for h,p in self.rows})!=15132:
            raise ValueError("unexpected number of canonical prefixes")
        sizes = [h.bit_count() for i in range(len(self.rows)) for h,_ in self.children(i)]
        if (self.length==675 and (len(sizes),min(sizes),max(sizes))!=(136188,158,188)):
            raise ValueError("wrong 11-lifts")
        if sorted([*EARLY,*SMALL,*WIDE])!=list(range(26)) or max(sizes)>192:
            raise ValueError("invalid packing")
        opts = [self.options(xy) for xy in {(row[0],row[1]) for _,row in self.rows}]
        if any(not 1<=len(d[j])<=(96 if j in WIDE else 64) for d in opts for j in SMALL+WIDE):
            raise ValueError("invalid domain width")
        print(f"L={self.length}: {len(self.rows)} roots, {len(sizes)} lifts, "
              f"{min(sizes)}..{max(sizes)} holes after period 11.",flush=True)



PIVOT = (0,1,7,2,3)  # 5,7,25,11,13
PIVOT_SMALL = [j for j in range(26) if j not in PIVOT and j not in WIDE]
EXTRA = (10,15,17,20,24)  # 35,49,55,65,77


def pair_choices(q,base,other):
    """Undominated visible teeth for pr, with p in {5,7} smaller than r."""
    p = 7 if q==77 else 5
    gap = GAPS[PERIODS.index(q)]
    step = GAPS[PERIODS.index(q//p)]

    def hit(x):
        return (x-base)%p not in (0,2) and (x-other)%(q//p) not in (0,step)

    result = []
    for a in range(q):
        if not visible(q,base,a):
            continue
        left,right = hit(a),hit(a+gap)
        if ((left and right) or (left and not hit(a-gap))
                or (right and not hit(a+2*gap))):
            result.append(a)
    return result


class PivotProblem(Problem):
    fixed = PIVOT
    small = PIVOT_SMALL
    control_keys = (4,5,6,8,9)  # 17,19,23,29,31

    def __init__(self,length):
        super().__init__(length)
        buckets = {}
        for _,(x,y,u,v,w) in self.rows:
            vs,ws = buckets.setdefault((x,y,u),(set(),set()))
            vs.add(v)
            ws.add(w)
        # 35 and 49 depend only on 5 and 7. Check the exact Cartesian product.
        original = {key+(v,w) for key,(vs,ws) in buckets.items() for v in vs for w in ws}
        if len(original)!=15132 or original!={row for _,row in self.rows}:
            raise ValueError("the original canonical roots do not factor")
        self.base = {key:(sorted(vs),sorted(ws)) for key,(vs,ws) in buckets.items()}
        self.pairs = {}
        for q,p,r in ((55,0,2),(65,0,3),(77,1,2)):
            for x in self.allowed[p]:
                for b in self.allowed[r]:
                    self.pairs[q,x,b] = [a for a in pair_choices(q,x,b)
                                           if a in self.allowed[PERIODS.index(q)]]
        rows = []
        for x,y,u in buckets:
            for a11 in self.allowed[2]:
                for a13 in self.allowed[3]:
                    pref = (x,y,u,a11,a13)
                    holes = (1<<length)-1
                    for j,a in zip(PIVOT,pref):
                        holes &= ~self.hits[j][a]
                    rows.append((holes,pref))
        self.rows = sorted(rows,key=lambda pair:pair[0].bit_count())

    def options(self,prefix):
        x,y,u,a11,a13 = prefix
        result = self.allowed.copy()
        result[10],result[15] = self.base[x,y,u]
        result[17] = self.pairs[55,x,a11]
        result[20] = self.pairs[65,x,a13]
        result[24] = self.pairs[77,y,a11]
        return result

    def children(self,index):
        return [self.rows[index]]

    def audit(self):
        for q,p,r in ((55,5,11),(65,5,13),(77,7,11)):
            # One simultaneous translation sets both prime phases to zero.
            g = GAPS[PERIODS.index(q)]
            other = GAPS[PERIODS.index(r)]
            primes = cuda.hits(q,p,2,0) | cuda.hits(q,r,other,0)
            choices = pair_choices(q,0,0)
            if len(choices)!={55:18,65:22,77:34}[q]:
                raise ValueError("bad number of canonical pairs")
            for a in range(q):
                old = cuda.hits(q,q,g,a)
                if not any(old & ~(primes | cuda.hits(q,q,g,b)) == 0 for b in choices):
                    raise ValueError(f"{q} lost an original hit")
            for x in self.allowed[PERIODS.index(p)]:
                for y in self.allowed[PERIODS.index(r)]:
                    shift = next(t for t in range(q) if t%p==x and t%r==y)
                    direct = {(a+shift)%q for a in choices} & set(self.allowed[PERIODS.index(q)])
                    if direct!=set(self.pairs[q,x,y]):
                        raise ValueError("the translated alternatives differ")
        counts = [h.bit_count() for h,_ in self.rows]
        if len(counts)!=6435 or (min(counts),max(counts))!=(167,183):
            raise ValueError("unexpected root population or width")
        for h,prefix in self.rows:
            opts = self.options(prefix)
            if any(not 1<=len(opts[j])<=64 for j in self.small):
                raise ValueError("bad size for a compact domain")
        print(f"L={self.length}: {len(counts)} roots, {min(counts)}..{max(counts)} holes, "
              "fixed periods 5,7,25,11,13.",flush=True)


def mask_text(problem,index):
    opts = problem.options(problem.rows[index][1])
    masks = [sum(1<<a for a in opts[j]) for j in EXTRA]
    return " ".join(f"{m & ((1<<64)-1)} {m>>64}" for m in masks)+"\n"


class Kernel:
    name = "free_13.cu"

    def read_bytes(self):
        # Preserve the shared layout, witness handling and bounded frontier.
        folder = ROOT/"src/cuda"
        source = (folder/"fork_cuda.cu").read_text(encoding="utf-8")
        loop = (folder/"free_13.cuh").read_text(encoding="utf-8")
        forced = (folder/"forced.cuh").read_text(encoding="utf-8")
        start = source.index("    int branch = 97, chosenPass = -1;")
        end = source.index("    int rare = 0x7fffffff;",start)
        tail = source[end:]
        if tail.count("if (branch > 1) {")!=1:
            raise RuntimeError("unexpected rare-cell rule")
        tail = tail.replace("if (branch > 1) {",
            "if (branch > 1 && (__popc(mask) <= 8 || branch > 2*PassCount)) {")
        return (source[:start]+loop+"\n"+forced+"\n"+tail).encode()


def device(nvrtc,problem):
    return cuda.Cuda(3,len(problem.small+WIDE),192,nvrtc,len(WIDE),True,
                     kernel_path=Kernel())


def gpu_root(gpu,problem,index,batch,control=None):
    domain = problem.options(problem.rows[index][1])
    if control:
        for j in problem.control_keys:
            domain[j] = [control[j]]
    while True:
        try:
            return cuda.search_partition(gpu,problem.length,PERIODS,GAPS,
                                         PIVOT if isinstance(problem,PivotProblem) else EARLY,
                                         problem.small,WIDE,
                                         problem.children(index),domain,problem.hits,batch,"left")
        except cuda.CudaError as exc:
            if exc.status!=2 or exc.operation!="cuMemAlloc_v2" or batch==1:
                raise
            batch = max(1,batch//2)
            print(f"GPU allocation failed, retrying root {index} with batch={batch}",flush=True)
        finally:
            gpu.clear()


def benchmark_indices(n,count=16,seed=675):
    rng = random.Random(seed)
    ix = [rng.randrange(i*n//count,(i+1)*n//count) for i in range(count)]
    return ix[::2]+ix[1::2]

def cpu_root(executable,problem,root_file,index,control=None):
    cmd = [str(executable),str(problem.length),str(root_file),str(index),"24","24","8","0"]
    if isinstance(problem,PivotProblem):
        path = root_file.with_name(f"mask-{problem.length}-{threading.get_ident()}.txt")
        path.write_text(mask_text(problem,index),encoding="ascii")
        cmd.insert(3,str(path))
        cmd.insert(1,"--pivot")
    if control:
        keys = [j for j in (2,3,4,5,6,8,9) if j not in problem.fixed]
        cmd.extend(f"{j}:{control[j]}" for j in keys)
    output = subprocess.run(cmd,check=True,capture_output=True,text=True).stdout.strip()
    if output.startswith(f"FREE13 YES index={index} length={problem.length} phases="):
        return list(map(int,output.split("phases=")[1].split())),0
    prefix = " ".join(map(str,problem.rows[index][1]))
    if (control or not output.startswith(f"FREE13 NO index={index} length={problem.length} ")
            or not output.endswith(" prefix="+prefix) or "\n" in output):
        raise ValueError(f"unexpected CPU answer: {output}")
    return None,int(output.split("nodes=")[1].split()[0])


def write_roots(problem,folder):
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/f"roots-{problem.length}.txt"
    data = problem.root_bytes()
    if not file.exists():
        file.write_bytes(data)
    if file.read_bytes()!=data:
        raise ValueError(f"incorrect input roots in {file}")
    return file


def verify_control(args):
    control = args.solver(674)
    index,v = control.control()
    gpu = device(args.nvrtc,control)
    try:
        witness,_ = gpu_root(gpu,control,index,args.batch,v)
        if witness is None:
            raise RuntimeError("CUDA positive control failed")
        control.check(index,witness)
    finally:
        gpu.close()
    if args.cpu_workers:
        witness,_ = cpu_root(args.cpu,control,write_roots(control,args.folder),index,v)
        control.check(index,witness)
    print("Verified positive control at 674, root",index,flush=True)


def signature(problem):
    digest = sha256(problem.root_bytes())
    for name in (Path(__file__), ROOT/"scripts/check_two_joint.py", ROOT/"scripts/check_two.py",
                 ROOT/"src/cuda/fork_cuda.py",ROOT/"src/cuda/fork_cuda.cu",
                 ROOT/"src/cuda/forced.cuh",ROOT/"src/cuda/free_13.cuh"):
        digest.update(name.read_bytes())
    return digest.hexdigest()


def search(args,problem):
    path = write_roots(problem,args.folder)
    ledger = args.folder/"completed.jsonl"
    stamp = signature(problem)
    done = set()
    cpu_stamp = sha256(args.cpu.read_bytes()).hexdigest() if args.cpu_workers else None
    if ledger.exists():
        with ledger.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                i = record["index"]
                if (record["signature"]!=stamp or type(i)!=int or not 0<=i<len(problem.rows)
                        or i in done or tuple(record["prefix"])!=problem.rows[i][1]
                        or record["backend"] not in ("cpu","gpu")):
                    raise ValueError("foreign, invalid or duplicate ledger entry")
                if record["backend"]=="cpu":
                    if not record.get("binary"):
                        raise ValueError("CPU entry without a binary hash")
                    if cpu_stamp and cpu_stamp!=record["binary"]:
                        raise ValueError("different CPU executable in ledger")
                if record["answer"] is not None:
                    problem.check(i,record["answer"])
                    print("Stored 675-cell cover:", *record["answer"])
                    return
                done.add(i)
    indices = (benchmark_indices(len(problem.rows),args.sample,args.seed)
               if args.sample else range(len(problem.rows)))
    queue = deque(i for i in indices if i not in done)
    print(f"{len(done)}/{len(problem.rows)} roots excluded, {len(queue)} selected now.",flush=True)
    lock = threading.Lock()
    stop = threading.Event()
    started = time.monotonic()
    answered = []
    times = {"cpu":[], "gpu":[]}

    def worker(backend):
        gpu = None
        try:
            if backend=="gpu":
                gpu = device(args.nvrtc,problem)
            while not stop.is_set() and not (args.folder/"pause").exists():
                with lock:
                    if not queue:
                        return
                    i = queue.popleft() if gpu else queue.pop()
                begin = time.monotonic()
                if gpu:
                    answer,count = gpu_root(gpu,problem,i,args.batch)
                else:
                    answer,count = cpu_root(args.cpu,problem,path,i)
                duration = time.monotonic()-begin
                if answer is not None:
                    problem.check(i,answer)
                    stop.set()
                record = dict(signature=stamp,index=i,prefix=problem.rows[i][1],backend=backend,
                              nodes=count,seconds=duration,answer=answer)
                if not gpu:
                    record["binary"] = cpu_stamp
                with lock:
                    with ledger.open("a",encoding="utf-8") as file:
                        file.write(json.dumps(record)+"\n")
                        file.flush()
                        os.fsync(file.fileno())
                    if answer is not None:
                        answered.append(answer)
                        print("675 cells covered:",*answer,flush=True)
                        return
                    done.add(i)
                    times[backend].append(duration)
                    print(f"{backend} root {i} excluded, {count:,} states, {duration:.3f}s, "
                          f"{len(done)}/{len(problem.rows)}",flush=True)
        except BaseException:
            stop.set()
            raise
        finally:
            if gpu is not None:
                gpu.close()

    if queue:
        with ThreadPoolExecutor(max_workers=1+args.cpu_workers) as pool:
            jobs = [pool.submit(worker,"gpu")]
            jobs.extend(pool.submit(worker,"cpu") for _ in range(args.cpu_workers))
            try:
                for job in jobs:
                    job.result()
            finally:
                stop.set()
    print(f"Wall time {time.monotonic()-started:.3f}s.")
    for backend,durations in times.items():
        print(f"{backend}: {len(durations)} exclusions in {sum(durations):.3f} worker seconds.")
    if not answered:
        if len(done)==len(problem.rows):
            print("No cover at 675. With the verified lower bound, M(13)=674.")
        else:
            print("Partial search. The global maximum is unresolved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit",action="store_true",help="verify the reduction without GPU (default)")
    mode.add_argument("--sample",type=int,nargs="?",const=16,metavar="N",
                      help="N reproducible roots, saved for reuse (default 16)")
    parser.add_argument("--seed",type=int,default=675,help="seed for --sample")
    mode.add_argument("--run",action="store_true",help="run or resume the full length-675 proof")
    parser.add_argument("--cpu-workers",type=int,default=0,help="additional CPU processes (AVX-512)")
    parser.add_argument("--cpu",type=Path,default=ROOT/"build"/("fork_search_13.exe" if os.name=="nt" else "fork_search_13"))
    parser.add_argument("--nvrtc")
    parser.add_argument("--batch",type=int,default=32768)
    parser.add_argument("--original",action="store_true",help="use the alternative partition of 15,132 roots")
    parser.add_argument("--folder",type=Path)
    args = parser.parse_args()
    if not 1<=args.batch<=65536 or not 0<=args.cpu_workers<=128:
        parser.error("invalid batch size or CPU worker count")
    args.solver = Problem if args.original else PivotProblem
    args.folder = args.folder or ROOT/"checkpoints"/("free13-fast-11" if args.original else "free13-fast")
    problem = args.solver(675)
    if args.sample is not None and not 1<=args.sample<=len(problem.rows):
        parser.error("sample size must be between 1 and the number of roots")
    problem.audit()
    args.solver(674).control()
    if not (args.run or args.sample):
        return
    if args.cpu_workers and not args.cpu.is_file():
        parser.error("build fork_search_13 or pass --cpu before adding CPU workers")
    args.cpu = args.cpu.resolve()
    verify_control(args)
    search(args,problem)


if __name__=="__main__":
    main()
