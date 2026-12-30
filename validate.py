from engine import *
import json, math
from decimal import Decimal
from scipy.optimize import brentq
R=ROOT/'results'; e=Engine(); checks=[]
def test(name,fn):
    try:
        count=fn(); checks.append(dict(test=name,status='PASS',cases=count))
    except Exception as exc:
        checks.append(dict(test=name,status='FAIL',error=repr(exc)))
def baseline():
    y=e.y; count=0
    for i,score in enumerate(y):
        a=list(map(lambda s:Decimal(str(s)),y)); n=len(a); mean=sum(a)/n; sd=(sum((v-mean)**2 for v in a)/n).sqrt(); zz=float((a[i]-mean)/sd)
        ranks=(1+sum(v>a[i] for v in a),sum(v>=a[i] for v in a))
        assert round(zz,2)==e.data.z_score[i] and ranks[0]<=i+1<=ranks[1]
        assert abs(float(sum(Decimal(str(v)) for v in e.x[i]))-score)<=.040001
        count+=1
    assert e.evaluate(np.zeros(10))['rank_best']==41
    return count
def source():
    a=pd.read_csv(R/'source_numeric_audit.csv'); assert a.cells.sum()==2160 and a.mismatch.sum()==0
    b=pd.read_csv(R/'source_color_audit.csv'); assert len(b)==180 and b['match'].all()
    return int(a.cells.sum())+len(b)
def decomp():
    q=json.loads((R/'structural_diagnostics.json').read_text()); a=pd.read_csv(R/'indicator_profile.csv'); assert abs(a.z_contribution.sum()+q['residual_z']-e.evaluate(np.zeros(10))['z_dynamic'])<1e-12
    assert abs(q['cov_sum']+q['residual_cov_share']-1)<1e-12 and abs(q['shapley_sum']-q['r2'])<1e-12
    return 3
def inverse():
    n=0
    for g in [0,.05,.1,.2,-.1]:
        p=e.rivals(g)
        for z in [0,.5,1,2,4,8,12]:
            score=e.required('z_dynamic',z,g)
            def zz(s):
                a=np.r_[p,s]; return (s-a.mean())/a.std()
            r=brentq(lambda s:zz(s)-z,0,1e6)
            assert abs(score-max(e.score,math.ceil((r-1e-9)*100)/100))<1e-7
            assert zz(score)>=z-1e-9; n+=1
        for rank in [1,8,10,18,35,41,95,96,180]:
            s=e.required('rank',rank,g); assert e.evaluate_score(s,g)['rank_worst']<=rank;n+=1
        for tier in [1,2,3,4]:
            s=e.required('tier',tier,g); assert int(e.evaluate_score(s,g)['tier'][1])<=tier;n+=1
    return n
def lp_output():
    a=json.loads((R/'optimization.json').read_text()); n=0
    for r in a:
        h=e.headroom(r['q']); h[[COLS.index(c) for c in r['locks']]]=0
        need=r['required_gain']
        if r['status']=='infeasible':
            assert need>h.sum()-1e-8; n+=1; continue
        assert r['status']=='optimal'
        d=np.array([r['delta'][c] for c in COLS]); assert (d>=-1e-8).all() and (d<=h+1e-7).all() and abs(d.sum()-need)<1e-6
        if r['objective']=='balanced':
            assert abs(r['objective_value']-(need/h.sum() if h.sum()>0 else 0))<1e-7
        else:
            # independent fractional-knapsack exact solution: largest headroom first
            rem=need; cost=0
            for cap in sorted(h,reverse=True):
                if cap>0:
                    take=min(rem,cap); cost+=take/cap;rem-=take
            assert abs(cost-r['objective_value'])<1e-6
        for sc in r['scenario']:
            k=r['target'];v=r['value']
            if k=='rank': assert sc['rank_worst']<=v
            elif k=='tier': assert int(sc['tier'][1])<=v
            else: assert sc[k]>=v-1e-8
        n+=1
    return n
def random_test():
    rng=np.random.default_rng(814); n=0
    for _ in range(250):
        h=rng.uniform(0,200,10); h[rng.random(10)<.2]=0
        w=rng.uniform(.1,10,10); gain=float(rng.uniform(0,1.1*h.sum()))
        r=e.optimize('score',e.score+gain,h,objective='weighted',weights=w)
        need=r['required_gain']; rem=need; cost=0
        for j in np.argsort(w):
            k=min(rem,h[j]);cost+=k*w[j];rem-=k
        if rem>1e-7: assert r['status']=='infeasible'
        else:
            assert r['status']=='optimal' and abs(cost-r['objective_value'])<1e-6
            b=e.optimize('score',e.score+gain,h,objective='weighted',weights=w,budget=max(0,cost-.01))
            if cost>.01: assert b['status']=='infeasible'
            a=e.optimize('score',e.score+gain,h,objective='weighted',weights=w,budget=cost+.01);assert a['status']=='optimal'
        n+=1
    return n
def properties():
    rng=np.random.default_rng(11); prev=None
    for _ in range(200):
        s=rng.uniform(0,1500);g=rng.uniform(-.2,.3); a=e.evaluate_score(s,g); b=e.evaluate_score(s+.01,g)
        assert b['z_dynamic']>=a['z_dynamic'] and b['rank_worst']<=a['rank_worst'] and int(b['tier'][1])<=int(a['tier'][1])
    tie=e.evaluate_score(218.63);assert tie['rank_worst']==96 and tie['rank_best']==94
    assert e.optimize('z_dynamic',2,locked=COLS)['status']=='infeasible'
    assert e.optimize('rank',41,locked=COLS)['status']=='optimal'
    for fun in [lambda:e.required('z_dynamic',14),lambda:e.evaluate([float('nan')]*10),lambda:e.optimize('rank',10,headroom=[-1]*10),lambda:e.required('rank',181)]:
        try: fun()
        except ValueError: pass
        else: raise AssertionError('bad input accepted')
    multi=e.optimize_targets([('z_dynamic',1),('tier',2),('rank',20)],growths=(0,.1))
    assert multi['status']=='optimal'
    for a in multi['scenario']: assert a['z_dynamic']>=1 and a['tier'] in ['Q1','Q2'] and a['rank_worst']<=20
    # Pareto: unit costs are illustrative, no real economics
    w=np.ones(10); f=e.tradeoff('z_dynamic',1,w)
    assert all(a['status']=='optimal' for a in f if a['fraction_cap']>=.3)
    return 209
for name,fn in [('G02_PDF_numeric_and_class',source),('full_population_decimal_reproduction',baseline),('exact_decompositions',decomp),('independent_inverse_bisection',inverse),('LP_saved_scenarios_analytic_optimality',lp_output),('random_weighted_greedy_and_budget',random_test),('monotonicity_ties_locks_inputs_multiobjective',properties)]:test(name,fn)
out={'checks':checks,'pass':sum(a['status']=='PASS' for a in checks),'fail':sum(a['status']=='FAIL' for a in checks),'temporal_prediction':'NOT_TESTABLE_NO_LONGITUDINAL_DATA','external_validation':'NOT_PERFORMED','official_scaling':'NOT_IDENTIFIED'}
(R/'validation.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if out['fail']: raise SystemExit(1)
