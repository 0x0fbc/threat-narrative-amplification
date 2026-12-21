"""Deterministic replay and independent integrity checks; no new fresh outcomes."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
W=Path(__file__).resolve().parent
ROOT=W.parents[2];SOURCE=ROOT/'work'/'study_v2'
sys.path.insert(0,str(SOURCE))
from design import Design
from runner import DataFactory,execute,scientific_json
from population import SEED_SCHEMA

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    amendment=json.loads((W/'amendment.json').read_text())
    sources_unchanged=all(sha(SOURCE/name)==value for name,value in amendment['source_sha256'].items())
    assert sources_unchanged
    assert sha(SOURCE/'prospective_analysis_plan.json')==amendment['analysis_plan_sha256']
    assert sha(SOURCE/'prospective_execution_plan.json')==amendment['execution_plan_sha256']
    design=Design();scenarios=[s for s in design.scenarios if s.module=='M1']
    replay_keys={(scenarios[i].id,g,d) for i in (0,1,47,48,49,431) for g,d in ((0,0),(29,1))}
    results={'original_sources_unchanged':sources_unchanged,'confirmation_checks':{}}
    hashes=[]
    for code in (91,92):
        family=f'confirmation_{code}';SEED_SCHEMA['families'][family]=code
        folder=W/family;manifest=json.loads((folder/'run_manifest.json').read_text())
        assert sha(folder/'results.jsonl')==manifest['results_file_sha256']
        rows=[json.loads(s) for s in (folder/'results.jsonl').read_text().splitlines()]
        bykey={(r['scenario_id'],r['graph_id'],r['draw']):r for r in rows}
        assert len(rows)==len(bykey)==25920
        assert set(k[0] for k in bykey)=={s.id for s in scenarios}
        factory=DataFactory(family)
        for sid,g,d in sorted(replay_keys):
            actual=execute(design.by_id[sid],factory,g,d)
            assert scientific_json(actual)==scientific_json(bykey[(sid,g,d)]['metrics'])
        prov=json.loads((folder/'graph_provenance.json').read_text())
        graph_hashes={g['graph_sha256'] for g in prov['graphs'].values()}
        population_hashes={g['population_sha256'] for g in prov['populations'].values()}
        assert len(graph_hashes)==270 and len(population_hashes)==60
        hashes.append((graph_hashes,population_hashes))
        a=json.loads((folder/'analysis.json').read_text())
        assert a['primary_rows']==25920 and a['primary_contrasts']==792
        fixed=a['methods']['fixed_SE']['classifications'];student=a['methods']['studentized']['classifications']
        assert len(fixed)==len(student)==972
        assert all(f['R_estimate']==s['R_estimate'] and f['B_estimate']==s['B_estimate'] for f,s in zip(fixed,student))
        assert all(np.isfinite(c['estimate']) and np.isfinite(c['standard_error']) for c in a['methods']['fixed_SE']['estimates'])
        assert all(c['R_lower']<=c['R_estimate']<=c['R_upper'] and c['B_lower']<=c['B_estimate']<=c['B_upper'] for c in fixed)
        results['confirmation_checks'][family]={'unique_executions':len(rows),'deterministic_replays_identical':len(replay_keys),
          'unique_graph_hashes':len(graph_hashes),'unique_population_hashes':len(population_hashes),
          'analysis_uses_unchanged_estimates_across_methods':True,'raw_file_sha256_verified':True}
    assert not (hashes[0][0]&hashes[1][0]) and not(hashes[0][1]&hashes[1][1])
    results['graph_or_population_hash_overlap_between_confirmations']=False
    original=json.loads((SOURCE/'main'/'graph_provenance.json').read_text())
    original_graphs={g['graph_sha256'] for g in original['graphs'].values()}
    original_populations={g['population_sha256'] for g in original['populations'].values()}
    assert all(not(g&original_graphs) and not(p&original_populations) for g,p in hashes)
    results['graph_or_population_hash_overlap_with_original']=False
    (W/'validation.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
