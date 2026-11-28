import json,sys,collections
rows=[json.loads(l) for l in open(sys.argv[1])]
for fr in (0.9,0.7,0.5):
  agg=collections.defaultdict(lambda:[0,0,0,0])  # its total, its saved, windows changed, final-window-miss worse>0.005
  for r in rows:
    nw=len(r['windows'])
    for wi,w in enumerate(r['windows']):
      if 'its' not in w: continue
      for its,pr in zip(w['its'],w['probes']):
        a=agg[r['task']]; a[0]+=sum(its)
        for i in range(1,len(pr)):
          if pr[i]<=0.01 and pr[i]>fr*pr[i-1] and i<len(pr)-1:
            a[1]+=sum(its[i+1:]); a[2]+=1
            if wi==nw-1 and pr[i]>0.005: a[3]+=1
            break
  for t,a in agg.items(): print(fr,t[:22],'its',a[0],'saved %.0f%%'%(100*a[1]/max(a[0],1)),'stops',a[2],'risky final',a[3])
