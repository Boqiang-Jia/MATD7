from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'data'
OUT = ROOT / 'figures' / 'mujoco_training_returns.png'
plt.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':9,'axes.titlesize':11,'axes.labelsize':9,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'
})

def read_training(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    return ([float(r['environment_steps']) for r in rows],
            [float(r['mean_episode_return']) for r in rows])

fig, axes = plt.subplots(1,3,figsize=(12.4,3.55),constrained_layout=True)
panels=[('HalfCheetah','halfcheetah_training.csv','MATD7-TARGET'),
        ('Hopper','hopper_training.csv','MATD7-TARGET'),
        ('Ant','ant_training.csv','MATD7 original')]
for ax,(task,file,variant) in zip(axes,panels):
    x,y=read_training(DATA/file)
    ax.plot(x,y,color='#111111',lw=2.0,label='MATD7')
    ax.set_title(task,fontweight='bold',pad=17)
    ax.text(.5,1.015,f'{variant} | seed 1',transform=ax.transAxes,
            ha='center',va='bottom',fontsize=7.5,color='#53616B')
    ax.set_xlabel('Training environment steps (millions)')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v/1e6:g}'))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis='both',color='#D9DEE3',lw=.55)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right',frameon=False,handlelength=1.5)
    ax.set_ylabel('Training episode return')
fig.savefig(OUT,dpi=300,bbox_inches='tight')
fig.savefig(OUT.with_suffix('.pdf'),bbox_inches='tight')
fig.savefig(OUT.with_suffix('.svg'),bbox_inches='tight')
print(OUT)
