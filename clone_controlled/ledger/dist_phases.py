import json,numpy as np
O={}
for N in (4,7):
    d=json.load(open(f"../results/dist_fault_{N}.json")); ev=[float(l.split()[1]) for l in open(f"../results/dist_events_{N}.txt")]; s=np.array(d["series"]); s=s[s[:,1]>0]; t0=s[0,0]; E=[t0]+ev+[s[-1,0]+1]; r=dict(sent=d["sent"],committed=d["committed"],verified=d["verified"],events_s=[round(e-t0,1) for e in ev])
    for a,b,n in zip(E,E[1:],("all_up","f_down","f_plus_1_down","after_restart")):
        m=(s[:,0]>=a)&(s[:,0]<b); l=s[m,1]-s[m,0]; c=s[(s[:,1]>=a+1)&(s[:,1]<b),1]; r[n]=dict(n=int(m.sum()),median=float(np.median(l)),p95=float(np.percentile(l,95)),max=float(l.max()),commits_from_1s_after_start=len(c),first_commit_s=round(float(c.min()-a),1) if len(c) else None)
    O[N]=r; print(N,json.dumps(r))
json.dump(O,open("../results/dist_fault.json","w"),indent=1)
