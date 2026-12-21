"""Paired original-SE and studentized max-t sensitivity for the primary grid."""
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json,math,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
W=Path(__file__).resolve().parent
SOURCE=ROOT/'work'/'study_v2'
sys.path.insert(0,str(SOURCE/'analysis'))
from analyze import classify_primary

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)

def block_matrix(path,contrasts):
    rows={};all_count=0
    with Path(path).open(encoding='utf-8') as file:
        for line in file:
            row=json.loads(line);all_count+=1
            if row['module']!='M1':continue
            key=(row['scenario_id'],row['graph_id'],row['draw'])
            if key in rows:raise ValueError('Duplicate M1 row')
            rows[key]=row['metrics']
    if len(rows)!=25920:raise ValueError(f'Expected25920 M1 rows, got {len(rows)}')
    cache={}
    for c in contrasts:
        for sid in c['weights']:
            key=(sid,c['metric'])
            if key not in cache:
                cache[key]=np.array([(rows[(sid,g,0)][c['metric']]+rows[(sid,g,1)][c['metric']])/2 for g in range(30)])
    X=np.zeros((30,len(contrasts)))
    for j,c in enumerate(contrasts):
        for sid,weight in c['weights'].items():X[:,j]+=weight*cache[(sid,c['metric'])]
    return X,len(rows),all_count

def paired_bootstrap(X,seed,replicates=5000,coverage=.95,chunk=128):
    X=np.asarray(X,float);n,p=X.shape
    mean=X.mean(axis=0);se=X.std(axis=0,ddof=1)/np.sqrt(n)
    constant=np.all(X==X[:1],axis=0);se[constant]=0
    valid=se>0
    rng=np.random.default_rng(np.random.SeedSequence(seed))
    max_fixed=np.zeros(replicates);max_t=np.zeros(replicates)
    zero_denominator_replicates=0;infinite_replicates=0;zero_over_zero=0
    for start in range(0,replicates,chunk):
        size=min(chunk,replicates-start)
        indices=rng.integers(0,n,size=(size,n))
        samples=X[indices][:,:,valid]
        means=samples.mean(axis=1)
        delta=np.abs(means-mean[valid])
        fixed=delta/se[valid]
        max_fixed[start:start+size]=fixed.max(axis=1) if valid.any() else 0
        star_se=samples.std(axis=1,ddof=1)/np.sqrt(n)
        exact_constant=np.all(samples==samples[:,:1,:],axis=1)
        star_se[exact_constant]=0
        z=star_se==0
        zero_denominator_replicates+=int(z.any(axis=1).sum())
        zero_over_zero+=int((z&(delta==0)).sum())
        student=np.divide(delta,star_se,out=np.full_like(delta,np.inf),where=~z)
        student[z&(delta==0)]=0
        maximum=student.max(axis=1) if valid.any() else np.zeros(size)
        infinite_replicates+=int(np.isinf(maximum).sum())
        max_t[start:start+size]=maximum
    # The higher order statistic preserves +infinity without percentile interpolation.
    order=int(math.ceil(coverage*(replicates-1)))
    critical_fixed=float(np.sort(max_fixed)[order]);critical_t=float(np.sort(max_t)[order])
    return mean,se,valid,{'fixed_SE':critical_fixed,'studentized':critical_t},dict(
       replicates=replicates,zero_denominator_replicates=zero_denominator_replicates,
       infinite_replicates=infinite_replicates,zero_over_zero_cells=zero_over_zero,
       seed=seed,order_statistic_zero_based=order,coverage=coverage)

def estimates(contrasts,mean,se,valid,critical):
    out=[]
    finite=math.isfinite(critical)
    for j,c in enumerate(contrasts):
        good=bool(valid[j] and finite)
        out.append(dict(c,estimate=float(mean[j]),standard_error=float(se[j]),
            lower=float(mean[j]-critical*se[j]) if good else None,
            upper=float(mean[j]+critical*se[j]) if good else None,
            status='estimated' if good else 'not_estimable',critical_value=critical if good else None))
    return out

def summarize(classes,original_classes):
    ref={(canonical(c['condition']),c['margin']):c for c in original_classes}
    bymargin={};groups=[]
    for margin in (.02,.01,.05):
        rows=[c for c in classes if c['margin']==margin]
        total={}
        for scope in ('all','positive_mixing','zero_mixing'):
            subset=[c for c in rows if scope=='all' or (c['condition']['mu']>0 if scope=='positive_mixing' else c['condition']['mu']==0)]
            total[scope]={'cases':len(subset),'dissociation':sum(c['dissociation'] is True for c in subset),
                'increased_amplification_and_belief_decrease':sum(c['material_amplification'] is True and c['belief_decrease'] is True for c in subset),
                'belief_decrease':sum(c['belief_decrease'] is True for c in subset),
                'not_estimable':sum(c['classification_status']!='estimable' for c in subset),
                'agreement_with_original_frozen_rule':sum(c['dissociation']==ref[(canonical(c['condition']),margin)]['dissociation'] for c in subset)}
            for beta in (0.,.5,1.,2.5):
                for mode in ('direct','reweight','both'):
                    v=[c for c in subset if c['condition']['beta_N']==beta and c['condition']['mode']==mode]
                    groups.append({'margin':margin,'scope':scope,'beta_N':beta,'mode':mode,'cases':len(v),
                        'dissociation':sum(c['dissociation'] is True for c in v),
                        'amplification_and_belief_decrease':sum(c['material_amplification'] is True and c['belief_decrease'] is True for c in v)})
        bymargin[str(margin)]=total
    return {'by_margin':bymargin,'by_beta_and_mode':groups}

def analyze(dataset):
    amendment=json.loads((W/'amendment.json').read_text(encoding='utf-8'))
    assert all(sha(SOURCE/name)==h for name,h in amendment['source_sha256'].items())
    assert sha(SOURCE/'prospective_analysis_plan.json')==amendment['analysis_plan_sha256']
    assert sha(SOURCE/'prospective_execution_plan.json')==amendment['execution_plan_sha256']
    plan=json.loads((SOURCE/'prospective_analysis_plan.json').read_text(encoding='utf-8'))
    original=json.loads((SOURCE/'main'/'analysis'/'analysis_results.json').read_text(encoding='utf-8'))
    contrasts=[c for c in plan['contrasts'] if c['family']=='primary'];assert len(contrasts)==792
    if dataset=='original':
        path=SOURCE/'main'/'results.jsonl';seed=amendment['bootstrap']['original_paired_seed'];dest=W/'original_sensitivity'
    else:
        spec=next(s for s in amendment['confirmation_datasets'] if s['name']==dataset)
        dest=W/dataset;path=dest/'results.jsonl';seed=spec['bootstrap_seed']
        run=json.loads((dest/'run_manifest.json').read_text(encoding='utf-8'))
        assert run['status']=='complete' and run['completed_executions']==25920
        assert sha(path)==run['results_file_sha256']
    dest.mkdir(exist_ok=True)
    start=time.perf_counter();X,rows,all_rows=block_matrix(path,contrasts)
    mean,se,valid,crit,boot=paired_bootstrap(X,seed)
    if dataset=='original':
        source={c['id']:c for c in original['contrasts']}
        np.testing.assert_allclose(mean,[source[c['id']]['estimate'] for c in contrasts],atol=1e-15,rtol=0)
        np.testing.assert_allclose(se,[source[c['id']]['standard_error'] for c in contrasts],atol=1e-15,rtol=0)
        assert abs(crit['fixed_SE']-original['families']['primary']['critical_value'])<1e-10
    methods={}
    for name,critical in crit.items():
        e=estimates(contrasts,mean,se,valid,critical);classes=classify_primary(plan,e)
        methods[name]={'critical':critical if math.isfinite(critical) else None,
            'critical_is_infinite':not math.isfinite(critical),'estimates':e,'classifications':classes,
            'summary':summarize(classes,original['primary_classifications'])}
    payload={'dataset':dataset,'dataset_role':'post_hoc_original_sensitivity' if dataset=='original' else 'dated_fresh_stream_confirmation',
        'source_rows':all_rows,'primary_rows':rows,'primary_contrasts':792,'methods':methods,'bootstrap':boot,
        'amendment_sha256':sha(W/'amendment.json'),'data_file_sha256':sha(path),
        'code_sha256':sha(__file__),'source_unchanged':True,'elapsed_seconds':time.perf_counter()-start,
        'interpretation':'Approximate simultaneous Monte Carlo bands, not empirical coverage calibration or human-population intervals.'}
    (dest/'analysis.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    np.save(dest/'primary_block_matrix.npy',X,allow_pickle=False)
    concise={'dataset':dataset,'critical':crit,'bootstrap':boot,'seconds':payload['elapsed_seconds'],
      'fixed_SE_summary':methods['fixed_SE']['summary']['by_margin']['0.02'],
      'studentized_summary':methods['studentized']['summary']['by_margin']['0.02']}
    print(json.dumps(concise,indent=2,allow_nan=False))
    return payload

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['original','confirmation_91','confirmation_92']);a=p.parse_args();analyze(a.dataset)
