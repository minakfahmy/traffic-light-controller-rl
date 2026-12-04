import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
parser=argparse.ArgumentParser(description='Compare 300- and 1200-episode REINFORCE experiments')
parser.add_argument('--short-results',type=Path,default=Path('results/reinforce_mixed.json'))
parser.add_argument('--long-results',type=Path,default=Path('results/reinforce_mixed_1200.json'))
parser.add_argument('--run-dirs',type=Path,nargs=3,default=[Path(f'results/reinforce/mixed_1200/seed{seed}') for seed in range(3)])
parser.add_argument('--output-dir',type=Path,default=Path('results/reinforce/plots'))
args=parser.parse_args()
out=args.output_dir
out.mkdir(parents=True,exist_ok=True)
old=json.loads(args.short_results.read_text())
new=json.loads(args.long_results.read_text())
names=['normal','heavy','imbalanced','time-varying']
fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
for ax,mode in zip(axes,['deterministic','sampled']):
 for shift,data,label,color in [(-.19,old,'300 episodes','#4c78a8'),(.19,new,'1200 episodes','#e07b39')]:
  means=[data['aggregate'][mode][n]['mean_reward'] for n in names]
  errors=[data['aggregate'][mode][n]['sample_sd_across_training_seeds'] for n in names]
  ax.bar(np.arange(4)+shift,means,.36,yerr=errors,capsize=4,label=label,color=color)
 ax.set_xticks(range(4),['Normal','Heavy','Imbalanced','Time-varying'],rotation=25,ha='right')
 ax.set_title(mode.capitalize()+' actions');ax.set_ylabel('Mean test reward');ax.legend();ax.grid(axis='y',alpha=.2);ax.axhline(0,color='gray',linewidth=.6)
fig.suptitle('Mixed-scenario REINFORCE: 300 vs 1200 training episodes')
fig.text(.5,.01,'Error bars: sample SD across three training seeds; five test episodes per model and scenario.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(out/'reinforce-mixed-300-vs-1200.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
for seed,ax in enumerate(axes):
 metrics=json.loads((args.run_dirs[seed]/'training_results.json').read_text())
 scores=np.array(metrics['eval_reward_by_scenario'])
 for index,name in enumerate(names):ax.plot(metrics['eval_episode'],scores[:,index],label=name,alpha=.7)
 ax.plot(metrics['eval_episode'],metrics['eval_reward'],color='black',label='All-scenario mean',linewidth=2)
 ax.axvline(300,color='gray',linestyle='--',label='Earlier training budget')
 selected=int(np.argmax(metrics['eval_reward']));ax.scatter(metrics['eval_episode'][selected],metrics['eval_reward'][selected],marker='*',s=110,color='black',zorder=4)
 ax.set_title(f'Training seed {seed}: seed-601 checkpoint validation');ax.set_ylabel('Mean reward');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=3)
axes[-1].set_xlabel('Training episode')
fig.tight_layout();fig.savefig(out/'reinforce-mixed-1200-validation.png',dpi=180);plt.close(fig)
comparison={'episodes':[300,1200],'test_seeds':[801,802,803,804,805],'modes':{}}
for mode in ['deterministic','sampled']:
 comparison['modes'][mode]={}
 for name in names+['all_scenarios']:
  first=old['aggregate'][mode][name];second=new['aggregate'][mode][name]
  comparison['modes'][mode][name]={'300_episodes':first,'1200_episodes':second,'change_in_mean':second['mean_reward']-first['mean_reward']}
(out/'reinforce-mixed-300-vs-1200.json').write_text(json.dumps(comparison,indent=2)+'\n')
print(json.dumps(comparison['modes'],indent=2))
