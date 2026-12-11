import numpy as np, json
cases=['weekly','oisst_monthly','hadisst','cobe2','ersst5','air20cr','ncep1']
out={}
for c in cases:
    R=dict(np.load(f'notes/runs/per_obs/{c}.npz'))
    g=np.abs(R['e_learn'])-np.abs(R['e_oi'])           # <0 learner better
    o={'n':len(g),'gain':float(g.mean())}
    # 1. does the learner inherit the product's error at the held-out site?
    ep,el,eo=R['e_prod'],R['e_learn'],R['e_oi']
    o['corr_learn_prod']=float(np.corrcoef(el,ep)[0,1]); o['corr_oi_prod']=float(np.corrcoef(eo,ep)[0,1])
    d=el-eo; o['slope_diff_on_prod']=float(np.polyfit(ep,d,1)[0])
    # 2. gain by distance to nearest input
    for lo,hi in ((0,1.5),(1.5,3),(3,6),(6,1e9)):
        m=(R['dist']>=lo)&(R['dist']<hi); o[f'gain_d{lo}-{hi}']=(float(g[m].mean()) if m.any() else None, float(m.mean()))
    # 3. gain by |product error| tercile at the site
    q=np.quantile(np.abs(ep),[1/3,2/3])
    for i,(lo,hi) in enumerate(((0,q[0]),(q[0],q[1]),(q[1],1e9))):
        m=(np.abs(ep)>=lo)&(np.abs(ep)<hi); o[f'gain_prodErr_t{i}']=float(g[m].mean())
    # 4. gain by |anomaly| tercile (extremes)
    q=np.quantile(np.abs(R['anom']),[1/3,2/3])
    for i,(lo,hi) in enumerate(((0,q[0]),(q[0],q[1]),(q[1],1e9))):
        m=(np.abs(R['anom'])>=lo)&(np.abs(R['anom'])<hi); o[f'gain_anom_t{i}']=float(g[m].mean())
    # 5. latitude bands
    for lo,hi in ((0,20),(20,40),(40,60),(60,90)):
        m=(np.abs(R['lat'])>=lo)&(np.abs(R['lat'])<hi); o[f'gain_lat{lo}-{hi}']=(float(g[m].mean()) if m.any() else None, float(m.mean()))
    out[c]=o
json.dump(out,open('notes/runs/per_obs/analysis.json','w'),indent=1)
for c,o in out.items():
    print(f"{c:14s} gain {o['gain']:+.4f} | corr(L,prod) {o['corr_learn_prod']:.2f} corr(OI,prod) {o['corr_oi_prod']:.2f} slope {o['slope_diff_on_prod']:+.3f}")
    print('   dist  ', {k[6:]:(round(v[0],3) if v[0] is not None else None, round(v[1],2)) for k,v in o.items() if k.startswith('gain_d')})
    print('   prodE ', [round(o[f'gain_prodErr_t{i}'],3) for i in range(3)], ' anom', [round(o[f'gain_anom_t{i}'],3) for i in range(3)])
    print('   lat   ', {k[8:]:(round(v[0],3) if v[0] is not None else None, round(v[1],2)) for k,v in o.items() if k.startswith('gain_lat')})
