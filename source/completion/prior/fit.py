"""Train, evaluate, and suggest completion candidates. Run from source: python -B completion/prior/fit.py"""
from complete import *
v=dict(np.load(D.parent.parent/'interaction/pose-interaction.npz',allow_pickle=False))
s=dict(np.load(D.parent/'visibility/support.npz',allow_pickle=False))
a,ep,t,h=training_data()
mask=ep<77 # left_ep1, left_ep4, left_ep5, left_ep6, hold out ep7 and ep8
model=train(a[mask])
print('train',mask.sum(),'heldout',(~mask).sum(),'mean',np.round(model[0],2),flush=True)
def stats(x,name):
    np.savetxt(D/(name+'.csv'),x,delimiter=',',fmt='%d,%d,%d,%.6f,%.6f',header='frame,side,digit,linear,prior',comments='')
    table={}
    for k in range(6):
        y=x if k==5 else x[x[:,2]==k]
        if not len(y):continue
        e=y[:,-2:]
        table[str(k)]=[len(y),np.mean(e,0).tolist(),np.median(e,0).tolist(),np.quantile(e,.90,axis=0).tolist()]
        print(name,k,len(y),np.round(np.mean(e,0),3),np.round(np.median(e,0),3),np.round(np.quantile(e,.9,axis=0),3),flush=True)
    return table
report=dict(train=int(mask.sum()),heldout=int((~mask).sum()))
report['external_deg']=stats(compare_external(a[~mask],ep[~mask],t[~mask],h[~mask],model),'external_deg')
for length in (30,60):
    k='masked_mm_'+str(length)
    report[k]=stats(evaluate(v,s,model,length),k)
(D/'measurements.json').write_text(json.dumps(report,indent=2))

