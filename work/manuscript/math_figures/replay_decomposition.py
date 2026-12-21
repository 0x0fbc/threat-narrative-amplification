"""Post hoc node-array replays of the ORIGINAL sample, never new main runs."""
from pathlib import Path
import hashlib, json, sys, time
import numpy as np

OWN = Path(__file__).resolve().parent
PROJECT = OWN.parents[1] / 'study_v2'
sys.path.insert(0, str(PROJECT))
from design import Design, MU, Q, BETA
from runner import DataFactory, execute

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def save_json(path, data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    started=time.time()
    plan=OWN/'posthoc_decomposition_plan_2026-11-01.json'
    assert plan.is_file()
    design=Design(); factory=DataFactory('main')
    selected={design.main(mu,q,b,D,m) for mu in MU for q in Q for b in BETA
              for D,m in [(0,'neither'),(1,'direct')]}
    originals={}
    with (PROJECT/'main/results.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['scenario_id'] in selected:
                originals[r['scenario_id'],r['graph_id'],r['draw']]=r['metrics']
    assert len(originals)==12960
    records=[]; max_replay_error=0.; max_identity_error=0.; max_stored_identity_error=0.
    with (OWN/'decomposition_pair_records.jsonl').open('w',encoding='utf-8') as out:
        for b in BETA:
            for mu in MU:
                for q in Q:
                    low=design.by_id[design.main(mu,q,b,0,'neither')]
                    high=design.by_id[design.main(mu,q,b,1,'direct')]
                    for gid in range(30):
                        for draw in (0,1):
                            a=execute(low,factory,gid,draw,keep_nodes=True)
                            z=execute(high,factory,gid,draw,keep_nodes=True)
                            pop=factory.population(low,gid,draw)
                            eligible=np.ones(low.n,dtype=bool); eligible[pop.seeds]=False
                            old=a['exposed'] & eligible
                            new=z['exposed'] & ~a['exposed'] & eligible
                            assert np.all(~a['exposed'] | z['exposed'])
                            assert np.all(~a['shared'] | z['shared'])
                            n=int(eligible.sum())
                            old_values=z['belief'][old]-a['belief'][old]
                            assert float(old_values.min(initial=0))>=-1e-14
                            new_values=z['belief'][new]-pop.prior[new]
                            reinforcement=float(old_values.sum()/n)
                            new_change=float(new_values.sum()/n)
                            total=z['mean_belief']-a['mean_belief']
                            stored_total=originals[high.id,gid,draw]['mean_belief']-originals[low.id,gid,draw]['mean_belief']
                            max_identity_error=max(max_identity_error,abs(total-reinforcement-new_change))
                            max_stored_identity_error=max(max_stored_identity_error,abs(stored_total-reinforcement-new_change))
                            for scenario,replay in ((low,a),(high,z)):
                                for key in ('mean_belief','share_rate','exposure_rate'):
                                    error=abs(replay[key]-originals[scenario.id,gid,draw][key])
                                    max_replay_error=max(max_replay_error,error)
                                    assert error<1e-12,(scenario.id,gid,draw,key,error)
                            rec=dict(beta_N=b,mu=mu,q=q,graph_id=gid,draw=draw,
                                     low_id=low.id,high_id=high.id,nonseeds=n,
                                     reinforcement_existing=reinforcement,new_exposure_change=new_change,
                                     total_belief_effect=float(total),old_exposure_fraction=float(old.sum()/n),
                                     new_exposure_fraction=float(new.sum()/n),
                                     new_positive=float(new_values[new_values>0].sum()/n),
                                     new_negative=float(new_values[new_values<0].sum()/n),
                                     amplification_effect=float(z['share_rate']-a['share_rate']))
                            records.append(rec);out.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
                print(f'Completed beta_N={b:g}, mu={mu:g}; {len(records)*2} original executions replayed',flush=True)
    fields=('reinforcement_existing','new_exposure_change','total_belief_effect','old_exposure_fraction',
            'new_exposure_fraction','new_positive','new_negative','amplification_effect')
    blocks=[]; contexts=[]
    for b in BETA:
        for mu in MU:
            for q in Q:
                rows=[r for r in records if r['beta_N']==b and r['mu']==mu and r['q']==q]
                assert len(rows)==60
                context_blocks=[]
                for gid in range(30):
                    paired=[r for r in rows if r['graph_id']==gid]
                    assert len(paired)==2
                    block=dict(beta_N=b,mu=mu,q=q,graph_id=gid,
                               **{k:float(np.mean([r[k] for r in paired])) for k in fields})
                    blocks.append(block);context_blocks.append(block)
                contexts.append(dict(beta_N=b,mu=mu,q=q,graph_blocks=30,draws_per_block=2,
                                     **{k:float(np.mean([r[k] for r in context_blocks])) for k in fields}))
    assert len(records)==6480 and len(blocks)==3240 and len(contexts)==108
    assert max_identity_error<1e-12 and max_stored_identity_error<1e-12
    save_json(OWN/'decomposition_block_means.json',blocks)
    save_json(OWN/'decomposition_context_means.json',contexts)
    manifest=dict(role='Descriptive post hoc ORIGINAL sample replay; not additional main-study executions',
                  dated='2026-11-01',replayed_executions=12960,pairs=6480,graph_block_records=3240,contexts=108,
                  max_replay_scalar_error=max_replay_error,max_decomposition_error=max_identity_error,
                  max_decomposition_vs_stored_effect_error=max_stored_identity_error,
                  all_exposure_and_amplifier_sets_nested=True,all_existing_reinforcement_nonnegative=True,
                  runtime_seconds=time.time()-started,python=sys.version,numpy=np.__version__,
                  original_results_sha256=sha(PROJECT/'main/results.jsonl'),
                  plan_sha256=sha(plan),code_sha256=sha(__file__),
                  original_source_sha256={p.name:sha(p) for p in PROJECT.glob('*.py')})
    save_json(OWN/'decomposition_manifest.json',manifest)
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
