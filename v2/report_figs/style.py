import matplotlib as mpl, matplotlib.pyplot as plt, os
OUT='/mnt/project-files/claude_outputs/report_figures/'; os.makedirs(OUT,exist_ok=True)
BLUE,ORANGE,AQUA,YELLOW,MAG,GREEN,VIOLET,RED='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647'
INK,INK2,GRID,GRAY='#191919','#666666','#e6e6e6','#b5b5b5'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.edgecolor':INK2,'axes.labelcolor':INK,
 'xtick.color':INK2,'ytick.color':INK2,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6,'axes.axisbelow':True,'lines.linewidth':2,
 'savefig.dpi':300,'savefig.bbox':'tight','savefig.pad_inches':0.03,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left'})
def save(fig,name):
    fig.savefig(OUT+name+'.png'); fig.savefig(OUT+name+'.pdf'); plt.close(fig); print('saved',name)
