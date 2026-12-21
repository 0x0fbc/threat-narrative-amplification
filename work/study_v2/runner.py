"""Fresh pilot and resumable study runner. Main execution requires --family main."""
from dataclasses import asdict
import argparse,hashlib,json,math,platform,sys,time
from pathlib import Path
import numpy as np
from design import Design,Scenario
from model import Parameters,simulate,MODEL_VERSION
from networks import block_graph,degree_preserving_chain,graph_diagnostics,graph_digest
from population import SEED_SCHEMA,graph_seed,draw_population,stream_key

ROOT=Path(__file__).resolve().parent

def scientific_json(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)

def source_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}

def population_digest(pop):
    h=hashlib.sha256()
    for name in ('prior','dread','identity','congruence','threshold','seeds'):
        h.update(name.encode());a=getattr(pop,name)
        dtype='<i8' if name=='seeds' else '<f8'
        h.update(np.asarray(a,dtype=dtype).tobytes())
    return h.hexdigest()

class DataFactory:
    def __init__(self,family):
        if family not in SEED_SCHEMA['families']:raise ValueError('Unknown family')
        self.family=family;self.graphs={};self.populations={};self.graph_metadata={};self.population_metadata={}
        self.chain_metadata={};self._chains={}

    @staticmethod
    def graph_key(s,gid):return f'{s.graph_kind}/N{s.n}/k{s.degree:g}/mu{s.mu:g}/g{gid:02d}'

    def graph(self,s,gid):
        key=self.graph_key(s,gid)
        if key not in self.graphs:
            if s.graph_kind=='sbm':
                seed=graph_seed(self.family,s.n,s.degree,s.mu,gid)
                graph=block_graph(s.n,s.degree,s.mu,seed)
                provenance={'stream_key':list(seed.entropy)}
            elif s.graph_kind=='degree_chain':
                if s.n!=1000 or s.degree!=12 or s.mu not in (.02,.15,.5):
                    raise ValueError('Undeclared degree-control graph')
                if s.mu==.02:
                    base=Scenario('graph-reference','M1',.02,.2,2.5,0.,'neither',n=s.n,degree=s.degree)
                    graph=self.graph(base,gid)
                    self.graphs[key]=graph
                    self.graph_metadata[key]={'alias_of':self.graph_key(base,gid),
                        'graph_sha256':graph_digest(graph),'target_mu':.02,
                        'diagnostics':self.graph_metadata[self.graph_key(base,gid)]['diagnostics']}
                    return graph
                chainkey=(s.n,s.degree,gid)
                if chainkey not in self._chains:
                    base=Scenario('graph-reference','M1',.02,.2,2.5,0.,'neither',n=s.n,degree=s.degree)
                    source=self.graph(base,gid)
                    seed=np.random.SeedSequence(stream_key(self.family,'rewiring',s.n,gid))
                    chain=degree_preserving_chain(source,targets=(.15,.5),seed=seed,max_attempts_per_swap=1000)
                    self._chains[chainkey]=chain
                    for target,(_,meta) in chain.items():
                        self.chain_metadata[f'N{s.n}/k{s.degree:g}/g{gid:02d}/mu{target:g}']={**meta,'stream_key':list(seed.entropy)}
                graph,metadata=self._chains[chainkey][s.mu]
                provenance={'rewiring':metadata}
            else:raise ValueError('Unknown graph kind')
            self.graphs[key]=graph
            self.graph_metadata[key]={**provenance,'graph_sha256':graph_digest(graph),
                'target_mu':s.mu,'diagnostics':graph_diagnostics(graph)}
        return self.graphs[key]

    def population(self,s,gid,draw):
        key=(s.n,gid,draw,tuple(s.prior_shape),s.identity_strength,s.alignment,s.seed_mode)
        if key not in self.populations:
            pop=draw_population(s.n,self.family,gid,draw,prior_shape=s.prior_shape,
                identity_strength=s.identity_strength,alignment=s.alignment,seed_mode=s.seed_mode)
            self.populations[key]=pop
            tag=f'N{s.n}/g{gid:02d}/b{draw}/prior{tuple(s.prior_shape)}/g{s.identity_strength:g}/align{int(s.alignment)}/seed{s.seed_mode}'
            self.population_metadata[tag]={'population_sha256':population_digest(pop),
                'base_actor_key':stream_key(self.family,'prior',s.n,gid,draw),
                'prior_shape':list(s.prior_shape),'identity_strength':s.identity_strength,
                'alignment':s.alignment,'seed_mode':s.seed_mode,'seed_count':len(pop.seeds)}
        return self.populations[key]

def parameters(s):return Parameters(**({'norm_weight':s.beta_N}|s.coefficients))

def execute(s,factory,gid,draw,keep_nodes=False):
    return simulate(factory.graph(s,gid),factory.population(s,gid,draw),
        threat=s.threat,credibility=s.q,evidence=s.evidence,mode=s.mode,p=parameters(s),keep_nodes=keep_nodes)

def run_id(family,s,gid,draw):return f'{family}/{s.id}/g{gid:02d}/b{draw}'

def _check_metrics(metrics):
    for key,value in metrics.items():
        if isinstance(value,float) and not math.isfinite(value):raise FloatingPointError(f'Nonfinite output: {key}')
    for key in ('share_rate','group0_share_rate','group1_share_rate','exposure_rate','mean_belief','low_belief_rate'):
        if not 0<=metrics[key]<=1:raise AssertionError((key,metrics[key]))

def run(output,family='pilot',graph_limit=None,draw_limit=None,resume=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    design=Design();export=design.export()
    if graph_limit is not None and (not isinstance(graph_limit,int) or graph_limit<1):raise ValueError('Invalid graph limit')
    if draw_limit is not None and draw_limit not in (1,2):raise ValueError('Invalid draw limit')
    if family=='main' and (graph_limit is not None or draw_limit is not None):
        raise ValueError('Main family uses the frozen full replication; use pilot for partial runs')
    code=source_hashes()
    payload={'model_version':MODEL_VERSION,'family':family,'graph_limit':graph_limit,'draw_limit':draw_limit,
        'seed_schema':SEED_SCHEMA,'design_sha256':hashlib.sha256(scientific_json(export).encode()).hexdigest(),
        'source_hashes':code,'python':platform.python_version(),'numpy':np.__version__,
        'planned_executions':design.execution_count(graph_limit,draw_limit),
        'main_study_results':family=='main'}
    manifest_path=output/'run_manifest.json';results_path=output/'results.jsonl'
    completed={};prior_provenance={'graphs':{},'degree_chains':{},'populations':{}}
    if manifest_path.exists() or results_path.exists():
        if not resume:raise FileExistsError('Output exists; explicit --resume is required')
        if not manifest_path.exists():raise ValueError('Missing resume manifest')
        previous=json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous['configuration']!=payload:raise ValueError('Code, runtime, or run configuration changed; use a fresh output')
        if (output/'graph_provenance.json').exists():
            prior_provenance=json.loads((output/'graph_provenance.json').read_text(encoding='utf-8'))
        if results_path.exists():
            for line in results_path.read_text(encoding='utf-8').splitlines():
                row=json.loads(line)
                if row['run_id'] in completed:raise ValueError('Duplicate existing run ID')
                completed[row['run_id']]=row
    else:
        manifest_path.write_text(json.dumps({'status':'running','configuration':payload},indent=2),encoding='utf-8')
        (output/'physical_design.json').write_text(json.dumps(export,indent=2),encoding='utf-8')
    expected_ids={run_id(family,s,g,d) for s in design.scenarios for g in range(min(s.graphs,graph_limit or s.graphs)) for d in range(min(s.draws,draw_limit or s.draws))}
    if not set(completed)<=expected_ids:raise ValueError('Unexpected resumed result IDs')
    factory=DataFactory(family);module_seconds={};module_counts={};start=time.perf_counter()
    with results_path.open('a',encoding='utf-8',newline='\n') as file:
        for s in design.scenarios:
            for gid in range(min(s.graphs,graph_limit or s.graphs)):
                for draw in range(min(s.draws,draw_limit or s.draws)):
                    ident=run_id(family,s,gid,draw)
                    if ident in completed:continue
                    t=time.perf_counter();metrics=execute(s,factory,gid,draw);_check_metrics(metrics)
                    row={'run_id':ident,'scenario_id':s.id,'module':s.module,'graph_id':gid,'draw':draw,'metrics':metrics}
                    file.write(scientific_json(row)+'\n');completed[ident]=row
                    module_seconds[s.module]=module_seconds.get(s.module,0)+time.perf_counter()-t
                    module_counts[s.module]=module_counts.get(s.module,0)+1
            if s.id.endswith('0000') or s==design.scenarios[-1]:
                file.flush()
                print(f'{family}: {len(completed):,}/{len(expected_ids):,} executions',flush=True)
    if set(completed)!=expected_ids:raise AssertionError('Incomplete run inventory')
    digest=hashlib.sha256()
    for ident in sorted(completed):digest.update((scientific_json(completed[ident])+'\n').encode())
    graph_path=output/'graph_provenance.json'
    materialized={'graphs':factory.graph_metadata,'degree_chains':factory.chain_metadata,'populations':factory.population_metadata}
    for kind,items in materialized.items():
        retained=prior_provenance.setdefault(kind,{})
        for key,value in items.items():
            if key in retained and retained[key]!=value:raise ValueError(f'Provenance mismatch on resume: {kind}/{key}')
            retained[key]=value
    graph_path.write_text(json.dumps(prior_provenance,indent=2),encoding='utf-8')
    manifest={'status':'complete','configuration':payload,'completed_executions':len(completed),
        'scientific_results_sha256':digest.hexdigest(),'elapsed_seconds':time.perf_counter()-start,
        'new_execution_counts':module_counts,'new_execution_seconds':module_seconds,
        'resumed_prior_executions':len(completed)-sum(module_counts.values()),
        'graph_provenance_scope':'Merged graph, actor, and degree-chain provenance across every invocation.'}
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

def preflight_degree_controls(output,count=20):
    factory=DataFactory('main')
    for gid in range(count):
        for mu in (.15,.5):factory.graph(Scenario('preflight','M6',mu,.2,0.,0.,'neither',graph_kind='degree_chain'),gid)
    payload={'family':'main','cascade_executions':0,'chains':count,'targets_per_chain':2,
             'status':'passed','seed_schema':SEED_SCHEMA,'degree_chains':factory.chain_metadata,
             'graphs':factory.graph_metadata,'source_hashes':source_hashes()}
    Path(output).write_text(json.dumps(payload,indent=2),encoding='utf-8')
    return payload

def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--family',choices=['pilot','main'],default='pilot')
    parser.add_argument('--graphs',type=int)
    parser.add_argument('--draws',type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.family=='pilot' and args.graphs is None:args.graphs=2
    result=run(args.output,args.family,args.graphs,args.draws,args.resume)
    print(json.dumps({'status':result['status'],'runs':result['completed_executions'],
                      'seconds':result['elapsed_seconds'],'sha256':result['scientific_results_sha256']},indent=2))

if __name__=='__main__':cli()
