"""Minimize center span for all catalog entries with multiple centers.

The phase vector and the minimum number of centers are fixed. Optionally require
that the prime pairs all belong to the center of the first fork. No GPU needed.
"""
import argparse
import json
from math import gcd, lcm

from centers import ROOT, balanced, centers, check_run, combine, passes, prime

DATA = ROOT / "data"
OUT = DATA / "center_spans.json"


def split_row(row):
    t = {q:g["t"] for g in row["centers"] for q in g["periods"]}
    return any(t[6*i-1] != t[6*i+1] for i in range(1,row["k"]+1))


def constraints(row):
    """Remove factors occurring in just one fork, but keep the shared powers."""
    raw = [((a+i) % q, q) for (q,i), a in zip(passes(row["k"]), row["phases"])]
    separate = split_row(row)
    parts = raw if separate else [combine(raw[j], raw[j+1]) for j in range(0,len(raw),2)]
    mods = [m for _,m in parts]
    result = []
    for j,(a,m) in enumerate(parts):
        common = gcd(m, lcm(*mods[:j], *mods[j+1:]))
        if common > 1:
            result.append((a%common, common, m if separate else j+1))
    return result


def partitions(vertices, limit):
    def degree(u):
        return sum((u[0]-v[0]) % gcd(u[1],v[1]) != 0 for v in vertices)
    order = sorted(vertices, key=degree, reverse=True)

    def visit(j, groups):
        if j == len(order):
            if len(groups) != limit:
                raise ValueError("the supplied number of centers is not minimal")
            yield groups
            return
        a,m,i = order[j]
        for c,(b,n,keys) in enumerate(groups):
            if (a-b) % gcd(m,n) == 0:
                joined = (*combine((a,m),(b,n)), keys+[i])
                yield from visit(j+1, groups[:c]+[joined]+groups[c+1:])
        if len(groups) < limit:
            yield from visit(j+1,groups+[(a,m,[i])])

    yield from visit(0,[])


def narrow(groups, bound):
    """Find a placement of minimum span strictly below bound, if one exists."""
    r = len(groups)
    vals = [a for a,m,i in groups]
    mods = [m for a,m,i in groups]
    pairs = [(gcd(mods[i],mods[j]), i,j) for i in range(r) for j in range(i)]
    # Even the closest representatives of any two centers must fit.
    lower = max(abs(balanced(vals[i]-vals[j],g)) for g,i,j in pairs)
    if lower >= bound:
        return None
    _,anchor,_ = max(pairs)
    order = [anchor]
    modulus = mods[anchor]
    while len(order) < r:
        i = max((j for j in range(r) if j not in order), key=lambda j:gcd(modulus,mods[j]))
        order.append(i)
        modulus = lcm(modulus,mods[i])
    coords = [0]*r
    result = None

    def inner(j, start, period, lo, hi):
        nonlocal result,bound
        i = order[j]
        g = gcd(period,mods[i])
        mid = (lo+hi)//2
        base = mid + balanced(vals[i]+start-mid,g)

        def trial(x):
            nonlocal result,bound
            left,right = min(x,lo),max(x,hi)
            if right-left >= bound:
                return False
            coords[i] = x
            if j+1 == r:
                bound = right-left
                result = bound, coords.copy()
            else:
                nxt = combine((start,period),(x-vals[i],mods[i]))
                inner(j+1,*nxt,left,right)
            return True

        # The nearest point minimizes immediate span. Only at the last
        # step is that alone sufficient. Otherwise check both rays.
        if not trial(base) or j+1 == r or bound <= max(hi-lo,lower):
            return
        for sign in (-1,1):
            x = base + sign*g
            while trial(x) and bound > max(hi-lo,lower):
                x += sign*g

    inner(1,-vals[anchor],mods[anchor],0,0)
    return result


def pure(i):
    return prime(6*i-1) and prime(6*i+1)


def recover(row, groups, fit):
    width,coords = fit
    by_key = {i:x for x,(_,_,keys) in zip(coords,groups) for i in keys}
    separate = split_row(row)
    zero = by_key[5 if separate else 1]
    # A fork or pass with no common factor goes to the first center for free.
    t = {q:by_key.get(q if separate else i, zero)-zero for q,i in passes(row["k"])}
    start = (0,1)
    for (q,i),a in zip(passes(row["k"]),row["phases"]):
        start = combine(start,((t[q]-a-i)%q,q))
    return {"span":width,"start":str(balanced(*start)),
            "centers":[{"t":x,"periods":[q for q,i in passes(row["k"]) if t[q]==x]}
                       for x in dict.fromkeys(t.values())]}


def solve(row):
    k = row["k"]
    orig = [int(g["t"]) for g in row["centers"]]
    diameter = max(orig)-min(orig)
    separate = split_row(row)
    if len(centers(row["phases"],separate)) != len(orig):
        raise ValueError("minimum number of centers changed")
    result = dict(model=row["models"][0],variant=row["variant"], split=separate,
                  k=k, length=row["length"], exact=row["exact"], phases=row["phases"],
                  original=orig, catalog_span=diameter, partitions=0, grouped_partitions=0)
    vertices = constraints(row)
    needed = {i for _,_,i in vertices if not separate and pure(i)}
    for groups in partitions(vertices,len(orig)):
        result["partitions"] += 1
        together = not separate and any(needed.issubset(keys) for _,_,keys in groups)
        result["grouped_partitions"] += int(together)
        key = "grouped" if together else "minimum"
        bound = result[key]["span"] if key in result else diameter+1
        fit = narrow(groups,bound)
        if fit is not None:
            sol = recover(row,groups,fit)
            result[key] = sol
            if "minimum" not in result or fit[0] < result["minimum"]["span"]:
                result["minimum"] = sol
    return result


def verify(row,entry):
    if (entry["phases"],entry["length"],entry["k"]) != (row["phases"],row["length"],row["k"]):
        raise ValueError("catalog and saved vector differ")
    k = row["k"]
    check_run(k,row["length"],row["phases"])
    assert entry["original"] == [int(g["t"]) for g in row["centers"]]
    separate = split_row(row)
    assert (entry["model"],entry["variant"],entry["split"]) == (row["models"][0],row["variant"],separate)
    assert entry["minimum"]["span"] <= entry["catalog_span"]
    if not separate:
        assert entry["minimum"]["span"] <= entry["grouped"]["span"] <= entry["catalog_span"]
    for key in (("minimum",) if separate else ("minimum","grouped")):
        sol = entry[key]
        ts = {q:g["t"] for g in sol["centers"] for q in g["periods"]}
        assert ts[5] == 0 and len(ts) == 2*k
        assert len(set(ts.values())) == len(row["centers"])
        assert max(ts.values())-min(ts.values()) == sol["span"]
        if not separate:
            assert all(ts[6*i-1]==ts[6*i+1] for i in range(1,k+1))
        if key == "grouped":
            assert all(ts[6*i-1]==0 for i in range(1,k+1) if pure(i))
        assert [(ts[q]-int(sol["start"])-i)%q for q,i in passes(k)] == row["phases"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the saved witnesses only")
    parser.add_argument("--write", action="store_true", help="update the JSON after a full search")
    args = parser.parse_args()
    if not __debug__ or (args.write and args.check):
        parser.error("run without -O and choose at most one mode")
    # Rebuild the input independently of the optimized catalog.
    from export_centers import build
    rows = [r for r in build() if len(r["centers"])>1]
    saved = json.loads(OUT.read_text()) if args.check else None
    out = []
    print("model k  catalog  grouped  minimum  partitions")
    for j,row in enumerate(rows):
        entry = saved[j] if args.check else solve(row)
        verify(row,entry)
        out.append(entry)
        print(row["models"][0], row["k"],entry["catalog_span"],entry.get("grouped",{}).get("span","-"),
              entry["minimum"]["span"],entry["partitions"],flush=True)
    if saved is not None and len(rows) != len(saved):
        raise ValueError("unexpected number of saved spans")
    if args.write:
        OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8",newline="\n")
    elif not args.check and OUT.exists() and out != json.loads(OUT.read_text()):
        raise ValueError("new search differs from saved data")


if __name__ == "__main__":
    main()
