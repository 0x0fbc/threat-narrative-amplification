"""Journal-width Graphite and plum copies; original releases remain untouched."""
from pathlib import Path
import os,sys,json,hashlib
from collections import Counter

OWN=Path(__file__).resolve().parent
WORK=OWN.parents[1]; STUDY=WORK/'study_v2'
OUT=OWN/'figures';OUT.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OWN/'.mplconfig')
sys.path.insert(0,str(WORK/'figure_style_packages'))
sys.path.insert(0,str(STUDY));sys.path.insert(0,str(STUDY/'analysis'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib import font_manager
for filename in ('arial.ttf','arialbd.ttf','ariali.ttf','arialbi.ttf'):
    f=Path('C:/Windows/Fonts')/filename
    if f.exists():font_manager.fontManager.addfont(str(f))
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,
 'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
 'svg.fonttype':'none','mathtext.fontset':'stixsans','text.color':'#30343B',
 'axes.labelcolor':'#30343B','xtick.color':'#30343B','ytick.color':'#30343B',
 'hatch.linewidth':.35,'axes.unicode_minus':True,'savefig.facecolor':'white'})

MU=(0,.02,.05,.10,.15,.20,.30,.40,.50);Q=(.2,.5,.8);BETA=(0,.5,1,2.5)
MODES=('direct','reweight','both');METRICS=('share_rate','mean_belief')
PLUM='#674963';OCHRE='#A67A31';GRAPHITE='#30343B';GRAY='#8E9097'
COLORS=dict(direct=PLUM,reweight=OCHRE,both=GRAPHITE)
MARKERS=dict(direct='s',reweight='^',both='D')
LABELS=dict(direct='Direct',reweight='Reweighting',both='Both')
X0=-.070
analysis=json.loads((STUDY/'main/analysis/analysis_results.json').read_text(encoding='utf-8'))
assert analysis['dataset_role']=='main' and analysis['main_execution_count']==62560
indexed={(r['condition']['mu'],r['condition']['q'],r['condition']['beta_N'],r['condition']['mode'],r['metric']):r
         for r in analysis['contrasts'] if r['family']=='primary' and r['kind']=='endpoint_threat_effect'}
assert len(indexed)==648
decomp=json.loads((OWN/'decomposition_context_means.json').read_text())
decidx={(r['mu'],r['q'],r['beta_N']):r for r in decomp}
manifest=[]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def style_axes(ax):
    ax.set_facecolor('white');ax.grid(axis='y',color='#D9D9DF',lw=.4,zorder=0)
    for spine in ax.spines.values():spine.set_color('#626269');spine.set_linewidth(.55)
    ax.tick_params(width=.5,length=2.5,pad=2.5)

def save(fig,stem,role,caption,**extra):
    for extension in ('png','svg','pdf'):
        kwargs={'dpi':400} if extension=='png' else {}
        fig.savefig(OUT/f'{stem}.{extension}',**kwargs)
    record=dict(stem=stem,role=role,width_inches=fig.get_figwidth(),height_inches=fig.get_figheight(),
                minimum_text_size_points=8,caption=caption,**extra)
    manifest.append(record);plt.close(fig)
    print('Saved '+stem,flush=True)

def break_mu_axis(ax,bottom=True):
    ax.axvspan(-.033,-.010,color='white',zorder=1)
    ax.axvline(-.023,color='#D0D0D5',lw=.55,zorder=1)
    ax.set_xlim(-.105,.525)
    ticks=[X0,.02,.15,.30,.50]
    ax.set_xticks(ticks);ax.set_xticklabels(['0*','.02','.15','.30','.50'])
    if bottom:
        kw=dict(transform=ax.get_xaxis_transform(),color='#626269',clip_on=False,lw=.6)
        ax.plot([-.030,-.020],[-.012,.012],**kw)
        ax.plot([-.018,-.008],[-.012,.012],**kw)

def effects(beta,role):
    fig,axes=plt.subplots(3,2,figsize=(5.45,6.30),sharex=True)
    fig.subplots_adjust(left=.12,right=.98,bottom=.105,top=.830,hspace=.40,wspace=.39)
    domains={}
    for metric in METRICS:
        vals=[100*r[b] for (mu,q,be,m,me),r in indexed.items() if me==metric for b in ('lower','upper')]
        domains[metric]=(min(vals)-1,max(vals)+1.2)
    for ri,q in enumerate(Q):
        for ci,metric in enumerate(METRICS):
            ax=axes[ri,ci];style_axes(ax);break_mu_axis(ax)
            ax.axhline(0,color=GRAY,lw=.65);ax.axhline(2,color=GRAY,lw=.7,ls=(0,(1.5,2)))
            for mode in MODES:
                rr=[indexed[mu,q,beta,mode,metric] for mu in MU]
                y=np.array([r['estimate']*100 for r in rr]);lo=np.array([r['lower']*100 for r in rr]);hi=np.array([r['upper']*100 for r in rr])
                ax.fill_between(MU[1:],lo[1:],hi[1:],color=COLORS[mode],alpha=.12,lw=0,zorder=2)
                kw=dict(color=COLORS[mode],marker=MARKERS[mode],markersize=3,lw=1.2,
                        markeredgewidth=.5,markerfacecolor='white' if mode=='reweight' else COLORS[mode],zorder=3)
                ax.plot(MU[1:],y[1:],ls=(0,(4,2)) if mode=='reweight' else '-',**kw)
                ax.errorbar([X0],[y[0]],yerr=[[y[0]-lo[0]],[hi[0]-y[0]]],fmt='none',ecolor=COLORS[mode],elinewidth=.7,capsize=1.4,zorder=2)
                ax.plot([X0],[y[0]],linestyle='none',**kw)
            ax.set_ylim(*domains[metric])
            ax.set_ylabel(r'$\Delta R$ (pp)' if ci==0 else r'$\Delta B$ (pp)')
            ax.text(.01,1.035,f'({chr(97+ri*2+ci)})  '+rf'$q={q:g}$',transform=ax.transAxes,fontsize=8,va='bottom')
            if ri==0:ax.set_title('Amplification' if ci==0 else 'Mean belief',pad=21)
            if ri==2:ax.set_xlabel(r'Between-community mixing $\mu$')
    handles=[Line2D([0],[0],color=COLORS[m],lw=1.3,ls=(0,(4,2)) if m=='reweight' else '-',
                     marker=MARKERS[m],markersize=3.5,label=LABELS[m]) for m in MODES]
    fig.text(.12,.984,rf'Belief reinforcement $\beta_N={beta:g}$',fontsize=9,va='top')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,.958),ncol=3,
               frameon=False,handlelength=1.7,columnspacing=1.25)
    caption=(f'Threat effects at belief reinforcement β_N={beta:g}. Rows show q=0.2, 0.5 and 0.8. '
             'Points are D=1 minus D=0 means over 30 paired graph blocks, each averaging two actor draws; '
             'shading and error bars show approximate simultaneous 95% Monte Carlo bands for the complete '
             '792-contrast primary family. The dotted horizontal line marks the 2-percentage-point materiality '
             'margin. The disconnected μ=0 limiting case (0*) occupies a separate left slot; lines and shading '
             'connect only μ≥0.02, with numerical spacing on that positive-mixing axis. Both columns show '
             'effects in percentage points (pp).')
    stem='figure_2_effects_beta_2p5' if beta==2.5 else 'supp_effects_beta_'+str(beta).replace('.','p')
    save(fig,stem,role,caption,beta_N=beta,estimates=162)

def regime(margin,role):
    rows=[r for r in analysis['primary_classifications'] if abs(r['margin']-margin)<1e-10]
    assert len(rows)==324
    lookup={(r['condition']['mu'],r['condition']['q'],r['condition']['beta_N'],r['condition']['mode']):r for r in rows}
    fig,axes=plt.subplots(4,3,figsize=(5.45,6.05),sharex=True,sharey=True)
    fig.subplots_adjust(left=.15,right=.985,top=.86,bottom=.215,hspace=.37,wspace=.13)
    fills=[PLUM,OCHRE,'#E1E2E6','white'];hatches=['','','','///']
    labels=['Dissociation','Both materially rise','Material amplification rise ruled out','Unresolved']
    xslots=[0]+[i+.45 for i in range(1,9)]
    counts=Counter()
    for ri,beta in enumerate(BETA):
        for ci,q in enumerate(Q):
            ax=axes[ri,ci]
            for mi,mode in enumerate(MODES):
                for xi,mu in enumerate(MU):
                    r=lookup[mu,q,beta,mode]
                    assert r['R_status']=='estimated' and r['B_status']=='estimated'
                    if r['R_lower']>margin and r['B_upper']<margin:cat=0
                    elif r['R_lower']>margin and r['B_lower']>margin:cat=1
                    elif r['R_upper']<=margin:cat=2
                    else:cat=3
                    counts[labels[cat]]+=1
                    ax.add_patch(Rectangle((xslots[xi]-.5,mi-.5),1,1,facecolor=fills[cat],
                                           edgecolor='#94949B',lw=.30,hatch=hatches[cat]))
            ax.set_xlim(-.5,8.95);ax.set_ylim(2.5,-.5)
            ax.axvline(.725,color='#626269',lw=.5)
            ax.set_yticks(range(3));ax.set_yticklabels(['Direct','Reweight','Both'])
            ax.set_xticks(xslots);ax.set_xticklabels(['0*']+[f'{x:g}' for x in MU[1:]],rotation=67,ha='right',rotation_mode='anchor')
            ax.tick_params(length=0,pad=2.5,labelleft=ci==0,labelbottom=ri==3)
            for s in ax.spines.values():s.set_visible(False)
            if ci==0:ax.text(0,1.10,rf'$\beta_N={beta:g}$',transform=ax.transAxes,fontsize=8,va='bottom')
            if ri==0:ax.set_title(rf'$q={q:g}$',pad=22)
    fig.text(.15,.985,f'Primary regimes at a {100*margin:g} pp margin',fontsize=9,va='top')
    fig.text(.58,.125,r'Between-community mixing $\mu$',ha='center',fontsize=8)
    handles=[Patch(facecolor=fills[i],edgecolor='#94949B',lw=.4,hatch=hatches[i],label=labels[i]) for i in range(4)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.008),ncol=2,frameon=False,
               handlelength=1.25,columnspacing=1.25,labelspacing=.6)
    caption=(f'Primary classification over all 324 mechanism–credibility–mixing–reinforcement cases at a '
             f'{100*margin:g}-percentage-point margin. Columns show source credibility q; rows show belief '
             'reinforcement β_N. Plum denotes a lower band above the margin for amplification and an upper '
             'band below the margin for mean belief. Ochre denotes lower bands above the margin for both '
             'outcomes. Gray rules out a material amplification rise; hatching denotes unresolved cases. '
             'Classification uses the approximate simultaneous 95% Monte Carlo bands for the registered '
             'primary family. The μ=0 limiting case (0*) is separated by a gap because community B is '
             'unreachable from community-A seeds. Cells index tested settings and do not imply equal numerical '
             'spacing or population prevalence. No primary band is nonestimable.')
    stem='figure_1_primary_regimes' if margin==.02 else 'supp_regimes_margin_'+str(margin).replace('.','p')
    save(fig,stem,role,caption,margin=margin,case_count=324,category_counts=dict(counts),unused_nonestimable_legend_removed=True)

def decomposition():
    fig,axes=plt.subplots(4,3,figsize=(5.45,6.75),sharex=True,sharey=True)
    fig.subplots_adjust(left=.115,right=.985,top=.83,bottom=.105,hspace=.39,wspace=.14)
    terms=[('reinforcement_existing',PLUM,'s','-', 'Previously exposed'),
           ('new_exposure_change',OCHRE,'^',(0,(4,2)),'Newly exposed'),
           ('total_belief_effect',GRAPHITE,'o',(0,(1.5,1.7)),'Total')]
    for ri,beta in enumerate(BETA):
        for ci,q in enumerate(Q):
            ax=axes[ri,ci];style_axes(ax);break_mu_axis(ax)
            ax.set_xticks([X0,.02,.15,.5]);ax.set_xticklabels(['0*','.02','.15','.50'])
            ax.set_ylim(-1,14.5);ax.set_yticks([0,5,10]);ax.tick_params(labelleft=ci==0,labelbottom=ri==3)
            ax.axhline(0,color=GRAY,lw=.6,zorder=1)
            for term,color,marker,ls,label in terms:
                y=[100*decidx[mu,q,beta][term] for mu in MU]
                ax.plot(MU[1:],y[1:],color=color,marker=marker,markersize=2.8,lw=1.2,ls=ls,
                        markeredgewidth=.55,markerfacecolor='white' if term=='total_belief_effect' else color,zorder=3)
                ax.plot([X0],[y[0]],color=color,marker=marker,markersize=2.8,lw=0,
                        markeredgewidth=.55,markerfacecolor='white' if term=='total_belief_effect' else color,zorder=3)
            if ci==0:
                ax.set_ylabel('Belief effect (pp)')
                ax.text(.02,1.04,rf'$\beta_N={beta:g}$',transform=ax.transAxes,fontsize=8,va='bottom')
            if ri==0:ax.set_title(rf'$q={q:g}$',pad=21)
            if ri==3:ax.set_xlabel(r'Mixing $\mu$')
    fig.text(.115,.985,'Direct pathway: exact belief decomposition',fontsize=9,va='top')
    fig.text(.115,.959,'Descriptive post hoc replay of the original sample',fontsize=8,va='top')
    handles=[Line2D([0],[0],color=color,ls=ls,marker=marker,markersize=3,lw=1.2,
                    markerfacecolor='white' if term=='total_belief_effect' else color,label=label)
             for term,color,marker,ls,label in terms]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.555,.936),ncol=3,frameon=False,
               handlelength=1.6,columnspacing=.9,handletextpad=.4)
    caption=('Exact decomposition of the direct-pathway mean-belief contrast into reinforcement among '
             'previously exposed nonseeds (plum) and change from prior belief among newly exposed nonseeds '
             '(ochre); the graphite curve is their sum. All terms use all nonseeds as the denominator. '
             'Columns show source credibility q and rows show β_N; every panel has the same vertical scale. '
             'Points average two paired actor draws within each of the 30 original graph blocks, then average '
             'blocks. This descriptive post hoc analysis reconstructs node states in 12,960 original-design '
             'executions (6,480 pairs); these deterministic replays are not additional main-study observations. '
             'The decomposition agrees with each stored belief contrast to within 2.75×10⁻¹⁶. No inferential '
             'intervals or additional hypothesis tests are introduced. The disconnected μ=0 limiting case '
             '(0*) occupies a separate slot; curves connect only μ≥0.02.')
    save(fig,'figure_3_belief_decomposition','main',caption,posthoc=True,contexts=108,replayed_executions=12960,
         inferential_intervals=False,common_y_scale=True)

def fixedw():
    from design import Design
    design=Design()
    selected={}
    for s in design.scenarios:
        if s.threat==1 and s.mode=='both' and s.mu in (.02,.15,.5) and s.q in (.2,.8) and (
            s.module=='M4' or (s.module=='M1' and s.beta_N==2.5)):
            selected[s.id]=(s.mu,s.q,s.beta_N)
    assert len(selected)==24
    data={key:np.full((20,2,2),np.nan) for key in selected.values()}
    with (STUDY/'main/results.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['scenario_id'] in selected and r['graph_id']<20:
                m=r['metrics'];data[selected[r['scenario_id']]][r['graph_id'],r['draw'],:]=[m['share_rate'],m['mean_belief']]
    assert all(np.isfinite(v).all() for v in data.values())
    fig,axes=plt.subplots(3,2,figsize=(5.45,5.95),sharex=True,sharey=True)
    fig.subplots_adjust(left=.12,right=.98,top=.82,bottom=.11,hspace=.43,wspace=.43)
    qcols={.2:PLUM,.8:OCHRE};qmarks={.2:'s',.8:'^'}
    for ri,mu in enumerate((.02,.15,.5)):
        for ci in range(2):
            ax=axes[ri,ci];style_axes(ax);ax.tick_params(labelleft=True)
            for q in (.2,.8):
                vals=np.stack([data[mu,q,b].mean(axis=1)[:,ci] for b in BETA],axis=1)*100
                if ci==0:assert np.array_equal(vals,np.repeat(vals[:,-1:],4,axis=1))
                for row in vals:ax.plot(BETA,row,color=qcols[q],lw=.45,alpha=.15,zorder=2)
                ax.plot(BETA,vals.mean(axis=0),color=qcols[q],lw=1.8,marker=qmarks[q],markersize=3.6,
                        markeredgewidth=.6,markerfacecolor='white' if q==.8 else qcols[q],zorder=3)
            ax.set_xlim(-.1,2.6);ax.set_ylim(0,100);ax.set_yticks([0,25,50,75,100])
            ax.set_xticks(BETA);ax.set_xticklabels(['0','.5','1','2.5'])
            ax.set_ylabel('Amplification (%)' if ci==0 else 'Mean belief (%)')
            ax.text(.01,1.04,f'({chr(97+ri*2+ci)})  '+rf'$\mu={mu:g}$',transform=ax.transAxes,fontsize=8,va='bottom')
            if ri==0:ax.set_title('Same transmission' if ci==0 else 'Different private belief',pad=22)
            if ri==2:ax.set_xlabel(r'Belief reinforcement $\beta_N$')
    fig.text(.12,.984,r'Fixed total relay influence $w=4$; both pathways; $D=1$',fontsize=9,va='top')
    handles=[Line2D([0],[0],color=qcols[q],marker=qmarks[q],lw=1.8,markersize=3.6,label=rf'$q={q:g}$') for q in (.2,.8)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,.955),ncol=2,frameon=False,columnspacing=2)
    caption=('Equal transmission with different private beliefs at fixed total relay influence w=4, D=1, '
             'and both threat pathways. Increasing β_N is exactly offset by α_N=4−β_N with α_B=1. Rows '
             'show μ=0.02, 0.15 and 0.50; colors distinguish q=0.2 and q=0.8. Thin traces show 20 paired '
             'graph-block means, each averaging two actor draws; heavy traces show their means. Left panels '
             'are pointwise identical across allocations in every underlying run, whereas mean belief differs. '
             'The β_N=2.5 reference reuses the first 20 matching M1 blocks, and other allocations are M4. '
             'Both outcomes are levels, not D=1−D=0 contrasts. This registered descriptive comparison has '
             'no inferential intervals. Y-axis numbers appear in both columns.')
    save(fig,'figure_4_fixed_w','main',caption,graph_blocks=20,draws_per_block=2,right_y_axis_numbers_visible=True)

def main():
    regime(.02,'main');effects(2.5,'main');decomposition();fixedw()
    for beta in BETA[:-1]:effects(beta,'supplement')
    for margin in (.01,.05):regime(margin,'supplement')
    payload=dict(width_inches=5.45,minimum_text_size_points=8,style='Graphite and plum',
        dataset='Original protocol-2.0 main sample plus explicitly marked deterministic descriptive replays',
        preserved_release=True,source_analysis_sha256=sha(STUDY/'main/analysis/analysis_results.json'),
        original_results_sha256=sha(STUDY/'main/results.jsonl'),
        source_decomposition_sha256=sha(OWN/'decomposition_context_means.json'),
        code_sha256=sha(__file__),numpy=np.__version__,matplotlib=matplotlib.__version__,figures=manifest)
    (OWN/'publication_figure_manifest.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (OWN/'figure_captions.txt').write_text('\n\n'.join(r['stem']+'\n'+r['caption'] for r in manifest)+'\n',encoding='utf-8')
    samples=[r for r in decomp if r['mu'] in (.02,.15,.5) and r['q'] in (.2,.8) and r['beta_N'] in (0,2.5)]
    (OWN/'decomposition_anchor_values.json').write_text(json.dumps(samples,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
