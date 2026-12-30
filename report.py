"""Validate the reference export and regenerate its portfolio figure."""
import json
from pathlib import Path
from statistics import median
from math import isclose
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
d = json.loads((root/'cellscope_results.json').read_text())
assert (d['threshold'],d['steps'],d['folds']) == (.5,100,5)
cpu,gpu = [d['training_ms'][k+' network'] for k in ('CPU','GPU')]
assert all(len(t)==15 and min(t)>0 for t in (cpu,gpu))
for m in d['metrics'].values():
    tn,fp,fn,tp = [m[k] for k in ('TN','FP','FN','TP')]
    assert tn+fp==357 and tp+fn==212
    assert isclose(m['accuracy'],(tp+tn)/569)
    assert isclose(m['specificity'],tn/357) and isclose(m['sensitivity'],tp/212)
assert d['metrics']['CPU network']==d['metrics']['GPU network']
c,g=median(cpu),median(gpu)
print(c,g,g/c,100*(1-c/g))
bg,ink,muted,teal,gold='#101b30','#f4f7fc','#b6c8df','#64e4c3','#ffbf76'
fig=plt.figure(figsize=(12,10),facecolor=bg)
def label(x,y,s,size,color=ink):
    fig.text(x,y,s,fontsize=size,color=color,weight='bold' if size>=17 else 'normal')
label(.07,.935,'CELLSCOPE    /    LAKSHYA CHAUHAN                                      PYTORCH   +   CUDA',14,teal)
label(.07,.855,f'The CPU took {100*(1-c/g):.1f}% less training time',31)
label(.07,.805,'Same small network, same classification metrics. Each dot represents one timed fit.',15,muted)
ax=fig.add_axes([.15,.568,.76,.18],facecolor=bg)
for i,(t,col) in enumerate([(cpu,teal),(gpu,gold)]):
    ax.scatter(t,[1-i+((j%5)-2)*.05 for j in range(15)],s=55,color=col,alpha=.75)
    ax.vlines(median(t),1-i-.23,1-i+.23,color=ink,lw=2)
    ax.text(median(t),1-i+.29,f'{median(t):.2f} ms',color=ink,ha='center',size=14)
ax.set(xlim=(0,360),ylim=(-.4,1.6),yticks=[1,0],yticklabels=['CPU','GPU'])
ax.tick_params(colors=ink,labelsize=13,length=0,pad=9)
ax.spines[:].set_visible(False)
ax.grid(axis='x',alpha=.12)
label(.07,.485,'Median of 15 fits per device   /   100 full-batch Adam steps   /   GTX 1650 Ti Max-Q',14,muted)
label(.07,.4,'Where the models made errors',23)
label(.07,.352,'569 samples   /   5-fold cross-validation   /   decision threshold 0.50',14,muted)
for j,(name,m) in enumerate(list(d['metrics'].items())[:2]):
    x=.07+j*.47
    label(x,.277,['Logistic regression','Neural network · CPU & GPU'][j],17)
    label(x,.216,f"{m['FN']} missed positives   ·   {m['FP']} false alarms",15,gold)
    label(x,.165,f"{m['accuracy']:.2%} accuracy",15)
label(.07,.067,'Wisconsin Diagnostic Breast Cancer dataset   /   Educational experiment, no clinical validation',13,muted)
fig.savefig(root/'benchmark.png',dpi=150)
