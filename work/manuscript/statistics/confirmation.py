"""Dated fresh-stream M1 replications; original source and study stay immutable."""
from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,platform,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
W=Path(__file__).resolve().parent
SOURCE=ROOT/'work'/'study_v2'
sys.path.insert(0,str(SOURCE))
from design import Design
from runner import DataFactory,execute,run_id,scientific_json
from population import SEED_SCHEMA

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(code):
    amendment=json.loads((W/'amendment.json').read_text(encoding='utf-8'))
    assert code in (91,92)
    assert all(sha(SOURCE/name)==digest for name,digest in amendment['source_sha256'].items())
    name=f'confirmation_{code}'
    dest=W/name
    if dest.exists():raise FileExistsError('A confirmation output must be fresh')
    dest.mkdir()
    SEED_SCHEMA['families'][name]=code  # In-memory namespace only; no source rewrite.
    design=Design();scenarios=[s for s in design.scenarios if s.module=='M1']
    assert len(scenarios)==432
    payload={'dataset_role':'confirmatory_primary_grid','family':name,'stream_family':code,
      'graphs':30,'draws':2,'scenarios':432,'executions':25920,
      'amendment_sha256':sha(W/'amendment.json'),'source_sha256':amendment['source_sha256'],
      'seed_schema':SEED_SCHEMA,'python':platform.python_version(),'numpy':np.__version__,
      'pooled_with_original':False,'status':'running'}
    (dest/'run_manifest.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    factory=DataFactory(name);counter=0;digest=hashlib.sha256();begin=time.perf_counter()
    rows=[]
    with (dest/'results.jsonl').open('x',encoding='utf-8',newline='\n') as file:
        for index,s in enumerate(scenarios):
            for graph in range(30):
                for draw in range(2):
                    metrics=execute(s,factory,graph,draw)
                    row={'run_id':run_id(name,s,graph,draw),'scenario_id':s.id,'module':'M1',
                         'graph_id':graph,'draw':draw,'metrics':metrics}
                    line=scientific_json(row)+'\n';file.write(line);rows.append(row);counter+=1
            if (index+1)%48==0:
                file.flush();print(f'{name}: {counter:,}/25,920',flush=True)
    assert counter==25920 and len({r['run_id'] for r in rows})==25920
    for row in sorted(rows,key=lambda r:r['run_id']):digest.update((scientific_json(row)+'\n').encode())
    payload.update(status='complete',completed_executions=counter,elapsed_seconds=time.perf_counter()-begin,
        scientific_results_sha256=digest.hexdigest(),results_file_sha256=sha(dest/'results.jsonl'))
    (dest/'run_manifest.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    (dest/'graph_provenance.json').write_text(json.dumps({'graphs':factory.graph_metadata,
       'populations':factory.population_metadata},indent=2),encoding='utf-8')
    assert all(sha(SOURCE/name)==value for name,value in amendment['source_sha256'].items())
    return {'name':name,'executions':counter,'seconds':payload['elapsed_seconds'],'digest':digest.hexdigest()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',type=int,choices=[91,92]);a=p.parse_args()
    print(json.dumps(run(a.family),indent=2))
