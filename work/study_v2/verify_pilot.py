"""Implementation acceptance checks, without estimating scientific regime maps."""
from dataclasses import replace
from itertools import product
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from design import Design,ACTIVE
from model import simulate_async
from population import stream_key
from runner import DataFactory,execute,parameters,scientific_json

PUBLIC_ARRAYS=('shared','exposed','relayers','fractions','share_time')
def public_equal(a,b):
    for name in PUBLIC_ARRAYS:np.testing.assert_array_equal(a[name],b[name])
    if a['history']!=b['history']:raise AssertionError('Public event histories differ')
    if a['transmitting_generations']!=b['transmitting_generations']:raise AssertionError('Duration differs')

def materialize_alias(design,alias):
    source=design.by_id[alias['source_id']];c=alias['logical_condition'];co=dict(source.coefficients)
    if 'alpha_D' in c:co['direct_threat']=c['alpha_D']
    if alias['module']=='M7':co['skepticism']=1.
    if alias['module']=='M12':
        field='attenuation' if c['setting'].startswith('kappa') else 'identity_threat'
        co[field]=0. if c['setting'].endswith('zero') else 2.
    return replace(source,threat=float(c.get('D',source.threat)),mode=c.get('mode',source.mode),
                   coefficients=co,graph_kind=c.get('graph_kind',source.graph_kind))

def verify(output,repeat=None):
    output=Path(output);d=Design()
    manifest=json.loads((output/'run_manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='complete' or manifest['configuration']['family']!='pilot':raise ValueError('Need a complete pilot')
    rows=[json.loads(x) for x in (output/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(rows)!=manifest['completed_executions']:raise AssertionError('Wrong row count')
    if len({x['run_id'] for x in rows})!=len(rows):raise AssertionError('Duplicate rows')
    bykey={(r['scenario_id'],r['graph_id'],r['draw']):r['metrics'] for r in rows}
    saturation={key:sum(r['metrics']['numerical_saturation'][key] for r in rows)
                for key in ('belief_zero','belief_one','propensity_zero','propensity_one')}
    if any(saturation.values()):raise FloatingPointError(f'Pilot score saturation: {saturation}')
    for row in rows:
        m=row['metrics'];s=d.by_id[row['scenario_id']]
        if m['transmitting_generations']>s.n:raise AssertionError('Finite-frontier bound failed')
        if m['low_belief_count']>m['endogenous_sharers']:raise AssertionError('Low-belief count invalid')
        if m['low_belief_fraction'] is None and m['endogenous_sharers']!=0:raise AssertionError('Invalid undefined conditional rate')
    factory=DataFactory('pilot');node_cache={}
    def nodes(s,g=0,b=0):
        key=(s.id,g,b)
        if key not in node_cache:node_cache[key]=execute(s,factory,g,b,True)
        return node_cache[key]
    checks={'all_module_result_rows':len(rows),'source_alias_equivalences':0,'fixed_w_full_trajectories':0,
            'direct_monotone_and_belief_decompositions':0,'fair_async_terminal_checks':0,
            'independent_repeat_digest':False}
    # Materialize every declared alias, including inactive-coefficient controls.
    for i,alias in enumerate(d.aliases):
        source=d.by_id[alias['source_id']];a=nodes(source)
        candidate=materialize_alias(d,alias)
        b=execute(candidate,factory,0,0,True)
        public_equal(a,b)
        for name in ('belief','at_share'):np.testing.assert_array_equal(a[name],b[name])
        checks['source_alias_equivalences']+=1
    for s in d.scenarios:
        if s.module!='M4':continue
        ref=d.by_id[s.reference_id]
        for gid,draw in product(range(2),range(2)):
            a=nodes(s,gid,draw);b=nodes(ref,gid,draw);public_equal(a,b)
            eligible=np.ones(s.n,dtype=bool);eligible[factory.population(s,gid,draw).seeds]=False
            observed=eligible&a['exposed']
            # Belief logits must differ by precisely the allocated relay coefficient.
            logita=np.log(a['belief'][observed])-np.log1p(-a['belief'][observed])
            logitb=np.log(b['belief'][observed])-np.log1p(-b['belief'][observed])
            np.testing.assert_allclose(logita-logitb,(s.beta_N-ref.beta_N)*a['fractions'][observed],atol=2e-12,rtol=1e-12)
            checks['fixed_w_full_trajectories']+=1
    for mu,q,beta in product((0.,.02,.05,.1,.15,.2,.3,.4,.5),(.2,.5,.8),(0.,.5,1.,2.5)):
        low=d.by_id[d.main(mu,q,beta,0,'neither')];high=d.by_id[d.main(mu,q,beta,1,'direct')]
        a=nodes(low);b=nodes(high);pop=factory.population(low,0,0)
        eligible=np.ones(low.n,dtype=bool);eligible[pop.seeds]=False
        if np.any(a['shared']&~b['shared']) or np.any(a['exposed']&~b['exposed']):raise AssertionError('Direct closure shrank')
        old=eligible&a['exposed'];new=eligible&b['exposed']&~a['exposed']
        if np.any(b['belief'][old]<a['belief'][old]-1e-14):raise AssertionError('Previously exposed direct belief declined')
        first=(b['belief'][old]-a['belief'][old]).sum()
        second=(b['belief'][new]-pop.prior[new]).sum()
        expected=(first+second)/eligible.sum()
        actual=b['mean_belief']-a['mean_belief']
        np.testing.assert_allclose(actual,expected,atol=2e-15,rtol=1e-12)
        checks['direct_monotone_and_belief_decompositions']+=1
    for mu,D,mode in product((0.,.15,.5),(0.,1.),('neither',*ACTIVE)):
        s=d.by_id[d.main(mu,.8,2.5,D,mode)]
        # The canonical zero-D/neither output is valid for all corresponding aliases.
        a=nodes(s);pop=factory.population(s,0,0)
        seed=np.random.SeedSequence(stream_key('verification','asynchronous_order',s.n,0,0,
                                             round(mu*10000),int(D),('neither',*ACTIVE).index(mode)))
        b=simulate_async(factory.graph(s,0),pop,D,.8,mode=mode,p=parameters(s),keep_nodes=True,seed=seed)
        for name in ('shared','exposed','relayers','fractions','belief'):np.testing.assert_array_equal(a[name],b[name])
        checks['fair_async_terminal_checks']+=1
    if repeat:
        other=json.loads((Path(repeat)/'run_manifest.json').read_text(encoding='utf-8'))
        if manifest['configuration']!=other['configuration']:raise AssertionError('Repeat was not an identical configuration')
        if manifest['scientific_results_sha256']!=other['scientific_results_sha256']:raise AssertionError('Independent repeat disagreed')
        checks['independent_repeat_digest']=True
    report={'status':'passed','scope':'Implementation pilot and invariants only; no scientific regime estimates.',
            'pilot_executions':len(rows),'main_study_executions':0,'checks':checks,
            'numerical_saturation_totals':saturation,'scientific_results_sha256':manifest['scientific_results_sha256']}
    (output/'acceptance_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--repeat',type=Path)
    args=parser.parse_args();print(json.dumps(verify(args.output,args.repeat),indent=2))
