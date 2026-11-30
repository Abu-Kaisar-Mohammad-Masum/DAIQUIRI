import csv,json,pathlib
import matplotlib.pyplot as plt
root=pathlib.Path('results'); rows=[]
for f in sorted(root.rglob('results.json')):
    gpu,model,dataset,method=f.relative_to(root).parts[:4]
    r=json.loads(f.read_text()); bits=json.loads((f.parent/'bitmap.json').read_text()); r.update(gpu=gpu,model=model,dataset=dataset,method=method,block_average_bits=sum(bits)/len(bits))
    if 'joules' in r: r['energy_kJ']=r['joules']/1000; r['power_kW']=r['watts']/1000
    rows.append(r)
if not rows: raise SystemExit('No completed runs')
with open('summary.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows)))); w.writeheader(); w.writerows(rows)
for metric in ['ppl','pass@1','pass@2','pass@3','pass@4','seconds','energy_kJ','power_kW','peak_bytes']:
    subset=[r for r in rows if metric in r]
    if not subset: continue
    fig,ax=plt.subplots(figsize=(max(8,len(subset)*.4),5)); ax.bar(range(len(subset)),[r[metric] for r in subset]); ax.set_xticks(range(len(subset)),[f"{r['gpu']}/{r['model']}/{r['dataset']}/{r['method']}" for r in subset],rotation=75,ha='right',fontsize=7); ax.set_ylabel(metric); fig.tight_layout(); fig.savefig(metric.replace('@','_')+'.pdf'); plt.close(fig)
