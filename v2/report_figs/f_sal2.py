import sys, json, numpy as np; from style import *
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
z=np.load(sys.argv[1],allow_pickle=True); sal=json.loads(str(z['sal_json']))
E={(e['query_id'],e['which']):e for e in sal}
from load import cat
# GPT-2 style byte-level BPE: map unicode symbols back to bytes
def b2u():
    bs=list(range(ord('!'),ord('~')+1))+list(range(ord('¡'),ord('¬')+1))+list(range(ord('®'),ord('ÿ')+1)); cs=bs[:]; n=0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256+n); n+=1
    return {chr(c):b for b,c in zip(bs,cs)}
U=b2u()
def dec(t): 
    try: return bytes([U[ch] for ch in t]).decode('utf-8',errors='replace')
    except KeyError: return t
CM=LinearSegmentedColormap.from_list('s',['#ffffff','#dbe9fb','#8fbaf2','#257de0','#0b4a99'])
def words(tokens,vals,start,end):
    out=[];cur=b'';v=0.0
    for t,x in zip(tokens[start:end],vals[start:end]):
        if t in ('[SEP]','[CLS]','[PAD]'):
            if cur: out.append((cur.decode('utf-8','replace'),v)); cur=b'';v=0.0
            out.append(('¶',None)); continue
        raw=bytes([U.get(ch,63) for ch in t])
        if raw[:1] in (b' ',b'\n') and cur: out.append((cur.decode('utf-8','replace'),v)); cur=b'';v=0.0
        cur+=raw.lstrip(); v+=abs(x)
    if cur: out.append((cur.decode('utf-8','replace'),v))
    return [(w.replace('<br />',' ').strip(),v) for w,v in out if w=='¶' or w.strip()]
def segs(e):
    tk=e['tokens']; seps=[i for i,t in enumerate(tk) if t=='[SEP]']; n=len(e['loo']); a_end=seps[n-1]
    b_end=next(i for i in seps if i>a_end)   # first field of side B = 'Product: <title>'
    return tk,np.array(e['gxi']),(1,a_end),(a_end+1,b_end)
def draw(ax,ws,scale,y0,width=0.98,lh=0.058,fs=7.0,rev_labels=True):
    r=ax.figure.canvas.get_renderer(); inv=ax.transAxes.inverted(); x0=0.06 if rev_labels else 0.0; x,y=x0,y0; k=1
    if rev_labels: ax.text(0,y,'R1',transform=ax.transAxes,fontsize=6.5,color=INK2,va='top',weight='bold')
    def put(w,x,y):
        t=ax.text(x,y,w,transform=ax.transAxes,fontsize=fs,va='top',ha='left'); bb=t.get_window_extent(r)
        (a,_),(b,_)=inv.transform([[bb.x0,bb.y0],[bb.x1,bb.y1]]); return t,b-a
    sp=put(' ',0,0); sp[0].remove(); sw=sp[1]
    for w,v in ws:
        if w=='¶':
            k+=1; x=x0; y-=lh*1.3
            if rev_labels: ax.text(0,y,f'R{k}',transform=ax.transAxes,fontsize=6.5,color=INK2,va='top',weight='bold')
            continue
        t,wd=put(w,x,y)
        if x+wd>width and x>x0: t.remove(); x=x0; y-=lh; t,wd=put(w,x,y)
        c=CM(float(min(v/scale,1.0))); t.set_bbox(dict(boxstyle='square,pad=0.1',fc=c,ec='none'))
        if v/scale>0.7: t.set_color('white')
        x+=wd+sw*0.9
    return y
def panel(ax,e,title,blab,other=None):
    tk,g,(a0,a1),(b0,b1)=segs(e); ws=words(tk,g,a0,a1); wb=words(tk,g,b0,b1)
    if wb and wb[0][0]=='Product:': wb=wb[1:]
    scale=np.percentile([v for _,v in ws+wb if v is not None],98)
    ax.axis('off'); ax.set_title(title,fontsize=8.5,loc='left',pad=2)
    ax.text(0,1.0,'Query: the five reviews',transform=ax.transAxes,fontsize=7,color=INK2,va='top',style='italic')
    y=draw(ax,ws,scale,0.93)
    ax.text(0,y-0.085,blab,transform=ax.transAxes,fontsize=7,color=INK2,va='top',style='italic')
    y=draw(ax,wb,scale,y-0.15,rev_labels=False)
    if other: ax.text(0,y-0.085,other,transform=ax.transAxes,fontsize=7,color=INK2,va='top',style='italic')
def figure(hit_q,miss_q,name='fig_ce_token_attribution'):
    fig=plt.figure(figsize=(7.0,6.4))
    gs=fig.add_gridspec(2,2,width_ratios=[3.3,1],height_ratios=[1,1.05],wspace=0.12,hspace=0.24,bottom=0.13)
    eh=E[(hit_q,'gold')]; em=E[(miss_q,'top')]; eg=E[(miss_q,'gold')]
    rows=[(eh,'(a) Correct: the gold product is ranked first','Gold product (title):',None),
          (em,'(b) Error: another gamer mug outranks the gold','Product ranked first by the model (title):',
           'Gold product: '+cat[eg['product']]['title'][:52]+'…'+f'\nCE score: gold {eg["score"]:.2f} < ranked first {em["score"]:.2f}')]
    for k,(e,title,blab,other) in enumerate(rows):
        ax=fig.add_subplot(gs[k,0]); panel(ax,e,title,blab,other)
        bx=fig.add_subplot(gs[k,1]); n=len(e['loo']); yy=np.arange(n)[::-1]
        if k==0:
            d=np.array(e['loo'])-e['score']; bx.barh(yy,d,height=0.5,color=BLUE)
        else:
            dg=np.array(eg['loo'])-eg['score']; dt=np.array(em['loo'])-em['score']
            bx.barh(yy+0.18,dt,height=0.34,color=ORANGE,label='product ranked first'); bx.barh(yy-0.18,dg,height=0.34,color=BLUE,label='gold product')
            bx.legend(frameon=False,loc='upper left',bbox_to_anchor=(-0.05,-0.09),fontsize=6.5,handlelength=1,borderaxespad=0)
        bx.axvline(0,color=INK2,lw=0.8); bx.set_yticks(yy); bx.set_yticklabels([f'R{i+1}' for i in range(n)],fontsize=7)
        bx.grid(axis='y',visible=False); bx.tick_params(axis='y',length=0)
        bx.set_title('Score change when\none review is removed',fontsize=7.2,loc='left',weight='normal',pad=2)
        bx.set_ylim(-0.6,n-0.4)
    cax=fig.add_axes([0.13,0.03,0.2,0.011])
    cb=mpl.colorbar.ColorbarBase(cax,cmap=CM,orientation='horizontal',norm=mpl.colors.Normalize(0,1)); cb.outline.set_visible(False)
    cb.set_ticks([0,1]); cb.set_ticklabels(['low','high']); cax.tick_params(labelsize=6.5,length=0)
    fig.text(0.36,0.035,'word importance for the large cross-encoder score:\n|gradient × input| summed over sub-word tokens, scaled per example',fontsize=6.5,color=INK2,va='center')
    save(fig,name)
figure(sys.argv[2],sys.argv[3])
