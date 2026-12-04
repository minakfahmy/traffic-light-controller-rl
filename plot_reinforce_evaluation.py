import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
parser=argparse.ArgumentParser(description='Compare original and equal-weighting REINFORCE test results')
parser.add_argument('--results',type=Path,default=Path('results/reinforce_uniform.json'))
parser.add_argument('--output-dir',type=Path,default=Path('results/reinforce/plots'))
args=parser.parse_args()
args.output_dir.mkdir(parents=True,exist_ok=True)
d=json.loads(args.results.read_text())
plt.rcParams.update({'font.size':11,'axes.titlesize':12})
if 'aggregate' in d:
 names=['normal','heavy','imbalanced','time-varying']
 fig,axes=plt.subplots(1,2,figsize=(8,4.8),sharey=True)
 for ax,mode in zip(axes,['deterministic','sampled']):
  means=[d['aggregate'][mode][name]['mean_reward'] for name in names]
  sd=[d['aggregate'][mode][name]['sample_sd_across_training_seeds'] for name in names]
  ax.bar(range(4),means,yerr=sd,capsize=4,color='#4c78a8' if mode=='deterministic' else '#e07b39',alpha=.8)
  for seed,run in enumerate(d['runs']):
   ax.scatter(np.arange(4)+(seed-1)*.08,[run['scenarios'][name][mode]['mean_reward'] for name in names],color='black',s=15,zorder=5)
  ax.set_xticks(range(4),['Normal','Heavy','Imbalanced','Time-varying'],rotation=35,ha='right')
  ax.set_title(mode.capitalize()+' actions');ax.set_ylabel('Mean test reward');ax.grid(axis='y',alpha=.2);ax.axhline(0,color='gray',linewidth=.6)
 fig.suptitle(f"Mixed-scenario reevaluation after {d.get('episodes', 300)} training episodes",fontsize=13)
 fig.tight_layout();fig.savefig(args.output_dir/'reinforce-mixed-evaluation.png',dpi=200);plt.close(fig)
 raise SystemExit(0)

colors=['#4c78a8','#e07b39']
fig,axes=plt.subplots(1,2,figsize=(8,4.3),sharey=True)
for ax,mode in zip(axes,['deterministic','sampled']):
 for run in d['runs']:
  values=[run['modes'][mode]['original_mean_reward'],run['modes'][mode]['candidate_mean_reward']]
  ax.plot([0,1],values,'o-',label=f"Training seed {run['training_seed']}",linewidth=1.8)
 ax.set_xticks([0,1],['Original','Equal weighting']);ax.set_title(mode.capitalize()+' actions');ax.set_ylabel('Mean test reward');ax.axhline(0,color='gray',linewidth=.6);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
fig.suptitle('Normal traffic: paired results across three training seeds',fontsize=13)
fig.tight_layout();fig.savefig(args.output_dir/'reinforce-normal-reevaluation-paired.png',dpi=200);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(8,4.3),sharey=True)
for ax,mode in zip(axes,['deterministic','sampled']):
 stats=d[mode];means=[stats['original_mean'],stats['candidate_mean']];sd=[stats['original_sample_sd'],stats['candidate_sample_sd']]
 ax.bar([0,1],means,yerr=sd,capsize=6,color=colors,width=.55)
 for x,mean in enumerate(means):ax.text(x,-.47,f'{mean:.4f}',ha='center',fontsize=11)
 ax.set_xticks([0,1],['Original','Equal weighting']);ax.set_ylim(-.5,.02);ax.set_title(mode.capitalize()+' actions');ax.set_ylabel('Mean test reward');ax.axhline(0,color='gray',linewidth=.6);ax.grid(axis='y',alpha=.2)
fig.suptitle('Normal traffic: mean and sample SD across three training seeds',fontsize=13)
fig.tight_layout();fig.savefig(args.output_dir/'reinforce-normal-reevaluation-summary.png',dpi=200);plt.close(fig)
print(json.dumps({mode:d[mode] for mode in ['deterministic','sampled']},indent=2))
