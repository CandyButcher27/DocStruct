"""Which numbered figures and tables are linked to their caption, against publisher XML.

    python scripts/score_figures.py fetch scripts/paper_sets.json tune DIR [i/n]
    python scripts/score_figures.py DIR OUT.json [i/n]      # prints key / linked / caption seen
    python scripts/score_figures.py compare BEFORE_DIR AFTER_DIR
"""
import sys,os,glob,json,re,collections
import xml.etree.ElementTree as ET
sys.path.insert(0,os.getcwd())
NUM=re.compile(r"\s*(?:supplementary\s+)?(fig(?:ure)?|table|scheme|chart)s?[.\s]*([A-Z]?\d+)",re.I)
def key(p):
    r=ET.parse(p).getroot(); out=set()
    b=r
    if b is None: return out
    for tag,k in (("fig","figure"),("table-wrap","table")):
        for f in b.iter(tag):
            m=NUM.match("".join((f.find("label").itertext())) if f.find("label") is not None else "")
            if m: out.add((k,m[2].upper()))
    return out
def one(p):
    import docstruct
    k=key(p[:-3]+"xml"); d=docstruct.parse(p).structure(); el={e["id"]:e for e in d["elements"]}
    got=set(); loose=set()
    for r in d["relations"]:
        if r["type"]=="caption_of":
            m=NUM.match(el[r["from"]]["text"] or "")
            if m: got.add((el[r["to"]]["type"],m[2].upper()))
    for e in d["elements"]:
        if e["type"]=="caption" and (m:=NUM.match(e["text"] or "")): loose.add(("table" if m[1][0] in "tT" else "figure",m[2].upper()))
    return os.path.basename(p)[:-4],sorted(k),sorted(got),sorted(loose)
def fetch(sets,name,out,part="0/1"):
    import urllib.error,urllib.request
    i,n=map(int,part.split("/")); os.makedirs(out,exist_ok=True)
    for doc in [d for s in name.split("+") for d in json.load(open(sets))[s]][i::n]:
        pid=doc.split("__")[1]
        for ext in ("pdf","xml"):
            for v in (1,2,3):
                try: data=urllib.request.urlopen(f"https://pmc-oa-opendata.s3.amazonaws.com/{pid}.{v}/{pid}.{v}.{ext}",timeout=120).read(); break
                except urllib.error.HTTPError as e:
                    if e.code not in (403,404) or v==3: raise
            open(f"{out}/{doc}.{ext}","wb").write(data)
def compare(before,after):
    def load(d): return {r[0]:[{tuple(x) for x in s} for s in r[1:]] for f in glob.glob(d+"/*.json") for r in json.load(open(f))}
    a,b=load(before),load(after)
    assert a.keys()==b.keys(),a.keys()^b.keys()
    print("| Kind | Journal | In paper | Linked before | Linked after | False before | False after |\n|---|---|---|---|---|---|---|")
    for kind in ("figure","table"):
        rows=collections.defaultdict(lambda:[0]*5)
        for n in a:
            k={x for x in a[n][0] if x[0]==kind}
            if not k: continue
            g,h=[{x for x in r[n][1] if x[0]==kind} for r in (a,b)]
            for j in (n.split("__")[0],"~all"):
                for c,v in enumerate((len(k),len(k&g),len(k&h),len(g-k),len(h-k))): rows[j][c]+=v
        for j,v in sorted(rows.items()): print("|",kind,"|",j,"|"," | ".join(map(str,v)),"|")
    for n in sorted(a):
        if (lost:=(a[n][0]&a[n][1])-b[n][1]): print("\nlost",n,sorted(lost))
if __name__=="__main__" and sys.argv[1] in ("fetch","compare"):
    globals()[sys.argv[1]](*sys.argv[2:])
elif __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    ps=sorted(glob.glob(sys.argv[1]+"/*.pdf")); 
    if len(sys.argv)>3: i,n=map(int,sys.argv[3].split("/")); ps=ps[i::n]
    with ProcessPoolExecutor(4) as e: R=list(e.map(one,ps))
    json.dump(R,open(sys.argv[2],"w"))
    for kind in ("figure","table"):
        J=collections.defaultdict(lambda:[0,0,0])
        for n,k,g,l in R:
            for x in k:
                if x[0]!=kind: continue
                for j in (n.split("__")[0],"ALL"):
                    J[j][0]+=1; J[j][1]+=tuple(x) in {tuple(y) for y in g}; J[j][2]+=tuple(x) in {tuple(y) for y in l}
        print(kind,"key/linked/caption seen:",{j:tuple(v) for j,v in sorted(J.items())})
