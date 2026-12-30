"""RSO-CMERC v1.0: conditional scenario engine, not a forecast."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
COLS=['funding','research_output','top25_journals','international_collaboration','highly_cited','hot_papers','citations_5y','h_index_5y','patents','impactful_projects']
ROOT=Path(__file__).resolve().parent
class Engine:
    def __init__(self,path=ROOT/'data/G02_180_centers.csv'):
        self.data=pd.read_csv(path).sort_values('rank').reset_index(drop=True)
        if len(self.data)!=180 or set(self.data.group)!= {'G02'} or list(self.data['rank'])!=list(range(1,181)): raise ValueError('G02 population required')
        self.x=self.data[COLS].to_numpy(float); self.y=self.data.total_score.to_numpy(float)
        self.i=40; self.base=self.x[self.i]; self.score=float(self.y[self.i]); self.peers=np.delete(self.y,self.i); self.peerx=np.delete(self.x,self.i,axis=0)
        if not np.isfinite(self.x).all() or not np.isfinite(self.y).all() or (self.x<0).any(): raise ValueError('invalid inputs')
    def rivals(self,growth=0):
        if not np.isfinite(growth) or growth<=-1: raise ValueError('growth > -1 required')
        return self.peers*(1+growth)
    def evaluate(self,delta,growth=0):
        d=np.asarray(delta,float)
        if d.shape!=(10,) or not np.isfinite(d).all() or (self.base+d<0).any(): raise ValueError('invalid changes')
        return self.evaluate_score(self.score+float(d.sum()),growth)
    def evaluate_score(self,s,growth=0):
        if not np.isfinite(s) or s<0: raise ValueError('invalid score')
        p=self.rivals(growth); y=np.r_[p,s]; r=1+int(np.sum(p>s+1e-8)); worst=1+int(np.sum(p>=s-1e-8)); ratio=s/max(y)
        return dict(score=s,z_fixed=(s-self.y.mean())/self.y.std(),z_dynamic=(s-y.mean())/y.std(),rank_best=r,rank_worst=worst,ratio=ratio,tier='Q'+str(4-min(3,int(np.floor(4*ratio+1e-12)))))
    def required(self,kind,value,growth=0):
        p=self.rivals(growth); n=len(p)+1; v=float(value)
        if not np.isfinite(v): raise ValueError('nonfinite target')
        if kind=='score': s=v
        elif kind=='rank':
            if v!=int(v) or not 1<=v<=n: raise ValueError('rank')
            s=0 if v==n else np.sort(p)[::-1][int(v)-1]+.01
        elif kind=='tier':
            if v not in (1,2,3,4): raise ValueError('tier')
            s=(4-v)*p.max()/4
        elif kind=='z_fixed': s=self.y.mean()+v*self.y.std()
        elif kind=='z_dynamic':
            if abs(v)>=np.sqrt(n-1): raise ValueError('z outside feasible theoretical range')
            s=p.mean()+v*np.sqrt(n*np.sum((p-p.mean())**2)/((n-1)*(n-1-v*v)))
        else: raise ValueError('unknown target')
        return max(self.score,float(np.ceil((s-1e-9)*100)/100))
    def headroom(self,q=.95):
        if not 0<=q<=1: raise ValueError('quantile')
        return np.maximum(np.quantile(self.peerx,q,axis=0)-self.base,0)
    def optimize(self,kind,value,headroom=None,locked=(),growths=(0,),objective='balanced',weights=None,budget=None):
        """Nonnegative score increments; no inferred real cost. Budget/weights user-supplied proxy."""
        growths=tuple(growths)
        if not growths: raise ValueError('empty growth scenarios')
        need=max(self.required(kind,value,g) for g in growths)-self.score
        h=self.headroom() if headroom is None else np.asarray(headroom,float).copy()
        if h.shape!=(10,) or not np.isfinite(h).all() or (h<0).any(): raise ValueError('headroom')
        for j in locked:
            if j not in COLS: raise ValueError('unknown lock')
            h[COLS.index(j)]=0
        w=np.ones(10) if weights is None else np.asarray(weights,float)
        if w.shape!=(10,) or not np.isfinite(w).all() or (w<=0).any(): raise ValueError('weights')
        bounds=[(0,float(a)) for a in h]
        if need>h.sum()+1e-8: return dict(status='infeasible',required_gain=need,max_gain=float(h.sum()),reason='headroom')
        A=[]; b=[]
        if budget is not None:
            if not np.isfinite(budget) or budget<0: raise ValueError('budget')
            A.append(np.r_[w,0]); b.append(budget)
        if objective=='balanced':
            # minimize maximum fraction of empirical headroom (not economic cost)
            for j in range(10):
                a=np.zeros(11); a[j]=1; a[-1]=-h[j]; A.append(a); b.append(0)
            c=np.r_[np.zeros(10),1]; bounds.append((0,1))
        elif objective=='weighted':
            c=np.r_[w,0]; bounds.append((0,0))
        elif objective=='fraction_sum':
            c=np.r_[np.divide(1,h,out=np.zeros(10),where=h>0),0]; bounds.append((0,0))
        else: raise ValueError('objective')
        r=linprog(c,A_ub=np.asarray(A) if A else None,b_ub=b if A else None,A_eq=[np.r_[np.ones(10),0]],b_eq=[need],bounds=bounds,method='highs')
        if not r.success: return dict(status='infeasible' if r.status==2 else 'solver_failure',required_gain=need,max_gain=float(h.sum()),reason=r.message)
        d=np.maximum(r.x[:10],0)
        return dict(status='optimal',required_gain=need,max_gain=float(h.sum()),delta=dict(zip(COLS,d)),objective=objective,objective_value=float(r.fun),fraction_max=float(np.max(np.divide(d,h,out=np.zeros(10),where=h>0))),scenario=[dict(growth=g,**self.evaluate(d,g)) for g in growths])
    def joint_peer_solutions(self,kind,value,growths=(0,),locked=()):
        """Restrict all ceilings to a single observed peer profile; not a feasibility claim."""
        out=[]
        for i,x in zip(np.delete(self.data['rank'].to_numpy(),self.i),self.peerx):
            h=np.maximum(x-self.base,0); r=self.optimize(kind,value,h,locked,growths)
            if r['status']=='optimal': out.append(dict(peer_rank=int(i),**r))
        return sorted(out,key=lambda a:(a['fraction_max'],a['peer_rank']))
    def optimize_targets(self,targets,**kwargs):
        """Conjunction of targets, and all growth scenarios. One-dimensional score suffices."""
        growths=tuple(kwargs.get('growths',(0,)))
        targets=tuple(targets)
        if not targets or not growths: raise ValueError('empty targets/scenarios')
        kwargs['growths']=growths
        s=max(self.required(k,v,g) for k,v in targets for g in growths)
        return self.optimize('score',s,**kwargs)
    def tradeoff(self,kind,value,weights,headroom=None,growths=(0,),locked=(),fractions=np.linspace(0,1,21)):
        """Minimize user-supplied weighted cost for each max headroom fraction."""
        h=self.headroom() if headroom is None else np.asarray(headroom,float)
        return [dict(fraction_cap=float(f),**self.optimize(kind,value,h*f,locked,growths,'weighted',weights)) for f in fractions]
