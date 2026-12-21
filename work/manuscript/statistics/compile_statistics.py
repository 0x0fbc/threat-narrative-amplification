"""Assemble transparent tables from all three unpooled computational datasets."""
from pathlib import Path
import csv,hashlib,json,math

W=Path(__file__).resolve().parent
ROOT=W.parents[2]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(row):return (json.dumps(row['condition'],sort_keys=True),row['margin'])
def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    payloads={name:json.loads((W/folder/'analysis.json').read_text(encoding='utf-8')) for name,folder in
      [('original','original_sensitivity'),('confirmation_91','confirmation_91'),('confirmation_92','confirmation_92')]}
    rows=[];grid=[];criticals=[];changes=[];mode_rows=[];comparisons=[];disagreements=[]
    for name,a in payloads.items():
        fixed=a['methods']['fixed_SE'];student=a['methods']['studentized']
        cf=fixed['critical'];ct=student['critical']
        base={key(c):c for c in fixed['classifications']}
        for method,obj in a['methods'].items():
            for margin,scopes in obj['summary']['by_margin'].items():
                for scope,v in scopes.items():
                    selected=[c for c in obj['classifications'] if c['margin']==float(margin) and
                      (scope=='all' or (c['condition']['mu']>0 if scope=='positive_mixing' else c['condition']['mu']==0))]
                    rows.append({'dataset':name,'method':method,'margin':float(margin),'scope':scope,**v,
                      'agreement_with_same_dataset_fixed_SE':sum(c['dissociation']==base[key(c)]['dissociation'] for c in selected)})
            grid.extend({'dataset':name,'method':method,**v} for v in obj['summary']['by_beta_and_mode'])
            for margin in (.02,.01,.05):
                for scope in ('all','positive_mixing','zero_mixing'):
                    for mode in ('direct','reweight','both'):
                        group=[g for g in obj['summary']['by_beta_and_mode'] if g['margin']==margin and g['scope']==scope and g['mode']==mode]
                        mode_rows.append({'dataset':name,'method':method,'margin':margin,'scope':scope,'mode':mode,
                          **{k:sum(g[k] for g in group) for k in ('cases','dissociation','amplification_and_belief_decrease')}})
            if method=='studentized':
                for c in obj['classifications']:
                    b=base[key(c)]
                    if c['dissociation']!=b['dissociation'] or c['belief_decrease']!=b['belief_decrease']:
                        changes.append({'dataset':name,'margin':c['margin'],**c['condition'],
                          'fixed_dissociation':b['dissociation'],'studentized_dissociation':c['dissociation'],
                          'fixed_belief_decrease':b['belief_decrease'],'studentized_belief_decrease':c['belief_decrease'],
                          'R_estimate':c['R_estimate'],'fixed_R_lower':b['R_lower'],'studentized_R_lower':c['R_lower'],
                          'B_estimate':c['B_estimate'],'fixed_B_upper':b['B_upper'],'studentized_B_upper':c['B_upper']})
        wider=sum(s['upper']-s['lower']>f['upper']-f['lower'] for f,s in zip(fixed['estimates'],student['estimates']) if f['status']==s['status']=='estimated')
        criticals.append({'dataset':name,'primary_contrasts':a['primary_contrasts'],'fixed_SE_critical':cf,
          'studentized_critical':ct,'studentized_to_fixed_halfwidth_ratio':ct/cf if ct is not None else None,
          'wider_studentized_bands':wider,'bootstrap_replicates':a['bootstrap']['replicates'],
          'zero_denominator_replicates':a['bootstrap']['zero_denominator_replicates'],
          'infinite_replicates':a['bootstrap']['infinite_replicates']})
    pairs=[]
    for name in payloads:
        pairs.append(((name,'fixed_SE'),(name,'studentized')))
    for method in ('fixed_SE','studentized'):
        for a,b in [('original','confirmation_91'),('original','confirmation_92'),('confirmation_91','confirmation_92')]:
            pairs.append(((a,method),(b,method)))
    for (an,am),(bn,bm) in pairs:
        a={key(c):c for c in payloads[an]['methods'][am]['classifications']}
        b={key(c):c for c in payloads[bn]['methods'][bm]['classifications']}
        for margin in (.02,.01,.05):
            for scope in ('all','positive_mixing','zero_mixing'):
                keys=[k for k,c in a.items() if c['margin']==margin and (scope=='all' or (c['condition']['mu']>0 if scope=='positive_mixing' else c['condition']['mu']==0))]
                comparisons.append({'dataset_a':an,'method_a':am,'dataset_b':bn,'method_b':bm,'margin':margin,'scope':scope,'cases':len(keys),
                  'dissociation_agreement':sum(a[k]['dissociation']==b[k]['dissociation'] for k in keys),
                  'joint_belief_decrease_agreement':sum((a[k]['material_amplification'] and a[k]['belief_decrease'])==(b[k]['material_amplification'] and b[k]['belief_decrease']) for k in keys)})
            for k,c in a.items():
                d=b[k]
                if c['margin']==margin and c['dissociation']!=d['dissociation']:
                    disagreements.append({'dataset_a':an,'method_a':am,'dataset_b':bn,'method_b':bm,'margin':margin,**c['condition'],
                      'dissociation_a':c['dissociation'],'dissociation_b':d['dissociation'],
                      **{f'{f}_{label}':row[f] for label,row in [('a',c),('b',d)] for f in ('R_estimate','R_lower','R_upper','B_estimate','B_lower','B_upper')}})
    write_csv(W/'endpoint_counts.csv',rows)
    write_csv(W/'counts_by_beta_mode.csv',grid)
    write_csv(W/'counts_by_mode.csv',mode_rows)
    write_csv(W/'critical_values.csv',criticals)
    write_csv(W/'studentization_classification_changes.csv',changes)
    write_csv(W/'classification_agreement.csv',comparisons)
    write_csv(W/'dissociation_disagreements.csv',disagreements)
    combined={'datasets':{name:{'role':a['dataset_role'],'bootstrap':a['bootstrap'],'summary':{method:obj['summary'] for method,obj in a['methods'].items()}} for name,a in payloads.items()},
      'critical_values':criticals,'datasets_not_pooled':True,
      'interpretation':'Grid-cell classifications of model outputs, not human-population prevalences or forecasting accuracy.'}
    (W/'compact_tables.json').write_text(json.dumps(combined,indent=2,allow_nan=False),encoding='utf-8')
    files=[p for p in W.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='statistics_manifest.json']
    manifest={'purpose':'Supplemental primary-grid computational confirmations and original studentized sensitivity',
      'files_sha256':{p.relative_to(W).as_posix():sha(p) for p in sorted(files)},
      'frozen_original_analysis_code_sha256':sha(ROOT/'work'/'study_v2'/'analysis'/'analyze.py'),
      'original_sources_unchanged':all(sha(ROOT/'work'/'study_v2'/name)==h for name,h in json.loads((W/'amendment.json').read_text())['source_sha256'].items())}
    (W/'statistics_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'criticals':criticals,'primary_margin_counts':[r for r in rows if r['margin']==.02],'source_unchanged':manifest['original_sources_unchanged']},indent=2))

if __name__=='__main__':main()
