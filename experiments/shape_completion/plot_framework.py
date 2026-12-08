"""Draw the two-branch completion and routing framework overview."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from plot_style import PALETTE

plt.rcParams.update({'font.family':['Times New Roman','DejaVu Serif'],'font.size':9})

fig,ax=plt.subplots(figsize=(10.2,3.7))
ax.set_xlim(0,10.2);ax.set_ylim(0,3.7);ax.axis('off')

def box(x,y,w,h,title,lines,edge,fill,ls='-'):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.06',
                     linewidth=1.0,edgecolor=edge,facecolor=fill,linestyle=ls)
    ax.add_patch(p)
    ax.text(x+w/2,y+h-0.14,title,ha='center',va='top',fontsize=9,weight='bold',color=PALETTE['ink'])
    for i,line in enumerate(lines):
        ax.text(x+w/2,y+h-0.36-0.19*i,line,ha='center',va='top',fontsize=7.8,color='#333333')

def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,
                                 linewidth=.9,color='#5A5F66',shrinkA=1,shrinkB=1))

# input protocols
ax.text(1.45,3.62,'Controlled partial observations',ha='center',va='top',fontsize=9.2,weight='bold')
box(0.25,2.15,2.45,.72,'Single orthographic view',['z-buffer at 64 × 64 bins','256 / 512 / 1,024 points'],PALETTE['input'],'#F4F5F6')
box(0.25,1.25,2.45,.72,'Full-surface sparse input',['uniform area sampling','256 / 512 / 1,024 points'],PALETTE['input'],'#F4F5F6')
box(0.25,0.35,2.45,.72,'Local patch removal',['Euclidean neighbourhood removed','10% / 25% / 40% at 512 points'],PALETTE['input'],'#F4F5F6')

for y in (2.51,1.61,0.71):
    arrow(2.72,y,3.02,y)

# branches
box(3.05,2.02,3.55,1.15,'PointNet baseline',
    ['shared MLP → max + mean pooling','fully connected decoder → absolute XYZ','1,024 output slots','only the first 512 slots are supervised'],
    PALETTE['pointnet'],'#EAF1F7')
box(3.05,0.42,3.55,1.15,'Geometry-aware Transformer',
    ['128 anchors × 16 nearest neighbours','3 encoder layers → query attention','anchor + bounded coarse/fine offsets','output tethered to observed points'],
    PALETTE['geotransformer'],'#FBEEE6')

for y1,y2 in ((2.58,2.45),(0.98,2.10)):
    arrow(6.62,y1,6.95,y2)

# router
box(6.98,1.78,3.0,.98,'Validation-selected router',
    ['branch chosen on validation CD-L1 only','|X| = 256 → Transformer','|X| ≥ 512 → PointNet'],
    PALETTE['routed'],'#E8F4F0')
arrow(8.48,1.76,8.48,1.40)

box(6.98,0.62,3.0,.78,'Completed point set',
    ['P = X ∪ P̂','896 points at 256 input; 1,024 otherwise'],
    PALETTE['ink'],'#F4F5F6')
ax.text(8.48,0.30,'scored with CD-L1, F-score and point-to-mesh distance',ha='center',va='center',
        fontsize=7.6,style='italic',color='#555555')

fig.subplots_adjust(left=0.01,right=0.99,top=0.99,bottom=0.01)
out='figures_final/00_framework_overview.png'
fig.savefig(out,dpi=300,bbox_inches='tight',facecolor='white')
print(out)
