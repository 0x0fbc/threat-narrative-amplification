"""Declared physical executions and explicit within-design reuse for protocol 2.0."""
from dataclasses import asdict,dataclass,field
from itertools import product
import json
from pathlib import Path

MU=(0.,.02,.05,.10,.15,.20,.30,.40,.50)
ANCHOR=(.02,.15,.50)
Q=(.2,.5,.8)
ENDQ=(.2,.8)
BETA=(0.,.5,1.,2.5)
CONTROL_BETA=(0.,1.,2.5)
ACTIVE=('direct','reweight','both')
STATES=((0.,'neither'),(1.,'direct'),(1.,'reweight'),(1.,'both'))
EXPECTED={'M1':(432,30),'M2':(96,30),'M3':(72,30),'M4':(72,20),
          'M5':(72,20),'M6':(48,20),'M7':(36,20),'M8':(72,20),
          'M9':(72,20),'M10':(36,20),'M11':(448,10),'M12':(64,10)}

@dataclass(frozen=True)
class Scenario:
    id:str
    module:str
    mu:float
    q:float
    beta_N:float
    threat:float
    mode:str
    setting:str='default'
    n:int=1000
    degree:float=12.
    evidence:float=0.
    prior_shape:tuple=(2.,4.)
    identity_strength:float=.5
    alignment:bool=True
    seed_mode:str='A'
    graph_kind:str='sbm'
    coefficients:dict=field(default_factory=dict)
    baseline_id:str=''
    reference_id:str=''
    graphs:int=30
    draws:int=2

class Design:
    def __init__(self):
        self.scenarios=[];self.aliases=[];self.by_id={};self._count={}
        self._main={};self._build()
        for module,(count,graphs) in EXPECTED.items():
            group=[x for x in self.scenarios if x.module==module]
            if len(group)!=count or any(x.graphs!=graphs for x in group):
                raise AssertionError((module,len(group),count))
        if self.execution_count()!=62560:raise AssertionError('Protocol count mismatch')
        for s in self.scenarios:
            if s.baseline_id not in self.by_id:raise AssertionError('Unresolved baseline')
            if s.reference_id and s.reference_id not in self.by_id:raise AssertionError('Unresolved reference')
        if any(a['source_id'] not in self.by_id for a in self.aliases):
            raise AssertionError('Unresolved alias')

    def add(self,module,mu,q,beta,D,mode,baseline=None,reference='',**kwargs):
        i=self._count.get(module,0);self._count[module]=i+1
        ident=f'{module}-{i:04d}'
        s=Scenario(id=ident,module=module,mu=float(mu),q=float(q),beta_N=float(beta),
                   threat=float(D),mode=mode,baseline_id=baseline or ident,
                   reference_id=reference,graphs=EXPECTED[module][1],**kwargs)
        self.scenarios.append(s);self.by_id[ident]=s
        return ident

    def alias(self,module,source,**condition):
        self.aliases.append({'module':module,'source_id':source,'logical_condition':condition})

    def main(self,mu,q,beta,D,mode):
        if D==0 or mode=='neither':D,mode=0.,'neither'
        return self._main[(float(mu),float(q),float(beta),float(D),mode)]

    def add_states(self,module,mu,q,beta,**kwargs):
        base=None
        for D,mode in STATES:
            ref=self.main(mu,q,beta,D,mode) if module!='M1' else ''
            ident=self.add(module,mu,q,beta,D,mode,baseline=base,reference=ref,**kwargs)
            if D==0:base=ident
            if module=='M1':self._main[(mu,q,beta,D,mode)]=ident
        for mode in ACTIVE:self.alias(module,base,mu=mu,q=q,beta_N=beta,D=0,mode=mode,setting=kwargs.get('setting','default'))
        self.alias(module,base,mu=mu,q=q,beta_N=beta,D=1,mode='neither',setting=kwargs.get('setting','default'))

    def _build(self):
        for mu,q,beta in product(MU,Q,BETA):self.add_states('M1',mu,q,beta)
        for mu,q,beta,alpha,mode in product(ANCHOR,ENDQ,BETA,(.5,2.),('direct','both')):
            self.add('M2',mu,q,beta,1,mode,baseline=self.main(mu,q,beta,0,'neither'),
                     reference=self.main(mu,q,beta,1,mode),coefficients={'direct_threat':alpha},setting=f'alphaD_{alpha:g}')
            self.alias('M2',self.main(mu,q,beta,0,'neither'),mu=mu,q=q,beta_N=beta,alpha_D=alpha,D=0,mode=mode)
        for mu,q,beta,mode in product(ANCHOR,ENDQ,BETA,ACTIVE):
            self.add('M3',mu,q,beta,.5,mode,baseline=self.main(mu,q,beta,0,'neither'),
                     reference=self.main(mu,q,beta,1,mode))
        for mu,q,beta in product(ANCHOR,ENDQ,(0.,.5,1.)):
            base=None
            for D,mode in STATES:
                ident=self.add('M4',mu,q,beta,D,mode,baseline=base,
                               reference=self.main(mu,q,2.5,D,mode),coefficients={'expressive_norm':4.-beta},
                               setting=f'w4_beta_{beta:g}')
                if D==0:base=ident
            for mode in ACTIVE:self.alias('M4',base,mu=mu,q=q,beta_N=beta,D=0,mode=mode)
            self.alias('M4',base,mu=mu,q=q,beta_N=beta,D=1,mode='neither')
        for mu,q,beta in product(ANCHOR,ENDQ,CONTROL_BETA):
            self.add_states('M5',mu,q,beta,alignment=False)
        for mu,q,beta in product(ANCHOR,ENDQ,CONTROL_BETA):
            if mu==.02:
                for D,mode in STATES:self.alias('M6',self.main(mu,q,beta,D,mode),mu=mu,q=q,beta_N=beta,D=D,mode=mode,graph_kind='degree_chain')
            else:self.add_states('M6',mu,q,beta,graph_kind='degree_chain')
        for mu,q,beta,mode in product(ANCHOR,ENDQ,CONTROL_BETA,('reweight','both')):
            self.add('M7',mu,q,beta,1,mode,baseline=self.main(mu,q,beta,0,'neither'),
                     reference=self.main(mu,q,beta,1,mode),coefficients={'skepticism':1.})
        for mu,q,beta in product(ANCHOR,ENDQ,CONTROL_BETA):
            for mode in ('neither',*ACTIVE):self.alias('M7',self.main(mu,q,beta,0,mode),mu=mu,q=q,beta_N=beta,D=0,mode=mode)
            for mode in ('neither','direct'):self.alias('M7',self.main(mu,q,beta,1,mode),mu=mu,q=q,beta_N=beta,D=1,mode=mode)
            self.add_states('M8',mu,q,beta,seed_mode='B')
            self.add_states('M9',mu,q,beta,seed_mode='balanced')
            co={'direct_threat':0.,'expressive_identity':0.,'expressive_norm':0.}
            base=self.add('M10',mu,q,beta,0,'neither',reference=self.main(mu,q,beta,0,'neither'),coefficients=co)
            high=self.add('M10',mu,q,beta,1,'reweight',baseline=base,
                          reference=self.main(mu,q,beta,1,'both'),coefficients=co)
            for mode in ACTIVE:self.alias('M10',base,mu=mu,q=q,beta_N=beta,D=0,mode=mode)
            for mode in ('neither','direct'):self.alias('M10',base,mu=mu,q=q,beta_N=beta,D=1,mode=mode)
            self.alias('M10',high,mu=mu,q=q,beta_N=beta,D=1,mode='both')
        general=[('e_neg2',{'evidence':-2.}),('e_pos2',{'evidence':2.}),
                 ('betaQ_half',{'coefficients':{'credibility_weight':.5}}),('betaQ_double',{'coefficients':{'credibility_weight':2.}}),
                 ('prior_2_2',{'prior_shape':(2.,2.)}),('prior_4_2',{'prior_shape':(4.,2.)}),
                 ('g_low',{'identity_strength':.2}),('g_high',{'identity_strength':.8}),
                 ('alphaB_half',{'coefficients':{'belief_share':.5}}),('alphaB_double',{'coefficients':{'belief_share':2.}}),
                 ('N_500',{'n':500}),('N_2000',{'n':2000}),('k_6',{'degree':6.}),('k_24',{'degree':24.})]
        for (name,options),mu,q,beta in product(general,(.02,.5),ENDQ,(0.,2.5)):
            self.add_states('M11',mu,q,beta,setting=name,**options)
        for field,name,value in [('attenuation','kappa_zero',0.),('attenuation','kappa_double',2.),
                                 ('identity_threat','eta_zero',0.),('identity_threat','eta_double',2.)]:
            for mu,q,beta,mode in product((.02,.5),ENDQ,(0.,2.5),('reweight','both')):
                self.add('M12',mu,q,beta,1,mode,setting=name,coefficients={field:value},
                         baseline=self.main(mu,q,beta,0,'neither'),reference=self.main(mu,q,beta,1,mode))
            for mu,q,beta in product((.02,.5),ENDQ,(0.,2.5)):
                for D,mode in ((0.,'neither'),(0.,'direct'),(0.,'reweight'),(0.,'both'),(1.,'neither'),(1.,'direct')):
                    self.alias('M12',self.main(mu,q,beta,D,mode),mu=mu,q=q,beta_N=beta,D=D,mode=mode,setting=name)

    def execution_count(self,graph_limit=None,draw_limit=None):
        return sum(min(s.graphs,graph_limit or s.graphs)*min(s.draws,draw_limit or s.draws) for s in self.scenarios)

    def export(self):
        return {'protocol_version':'2.0','nominal_runs':self.execution_count(),
                'physical_scenario_count':len(self.scenarios),'scenarios':[asdict(s) for s in self.scenarios],
                'aliases':self.aliases,
                'reuse_scope':'Only declared within-design aliases are cached; equal effective cues across distinct sensitivity labels may be executed separately.',
                'module_counts':{m:{'scenarios':c,'graphs':g,'draws':2,'runs':c*g*2} for m,(c,g) in EXPECTED.items()}}

if __name__=='__main__':
    d=Design();print(json.dumps({'physical_scenarios':len(d.scenarios),'aliases':len(d.aliases),'nominal_runs':d.execution_count(),'pilot_2graphs_2draws':d.execution_count(2,2)},indent=2))
