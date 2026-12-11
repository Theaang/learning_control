from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from plot_utils import table
import matplotlib.pyplot as plt

def macaque_figure():
    rt = table("perle_reaction_time")
    curves = table("perle_accuracy_dmfc")
    colors = {"OLD":"#3E7397","NEW":"#DDAA34"}
    origin = curves.loc[curves.day.eq(1),"first_novel"].iloc[0]
    fig,axes = plt.subplots(3,2,figsize=(7.35,6.10),sharey="row")
    fig.subplots_adjust(left=.112,right=.982,bottom=.105,top=.855,hspace=.55,wspace=.13)

    for row,title in enumerate(("Reaction time (ms)","Choice accuracy (%)","DMFC spatial tuning (√Hz)")):
        axes[row,0].set_title(title,loc="left",fontsize=9,pad=5)
    for day,(a,b,c) in enumerate(axes.T,1):
        center=(a.get_position().x0+a.get_position().x1)/2
        fig.text(center,.925,f"Day {day}",ha="center",fontsize=9.5)
        for model,color in colors.items():
            track=rt.loc[rt.day.eq(day)&rt.target.eq(model)].sort_values("trial")
            a.plot(track.trial,track.rt,color=color,lw=1.9)
        a.axvline(0,color="#90969b",lw=.74,ls="--")
        a.axhline(250,color="#BAC1C5",lw=.58,ls=":")
        a.set(xlim=(-20,120),ylim=(200,335),yticks=[200,300],
              xticks=[0,60,120],xticklabels=["0","+60","+120"])

        q=curves.loc[curves.day.eq(day)].copy()
        q["Trial"]=q.x-origin
        intro=q.first_novel.iloc[0]-origin
        limits=(q.start.iloc[0]-origin,q.stop.iloc[0]-origin)
        for model,color in colors.items():
            track=q.loc[q.target.eq(model)]
            b.plot(track.Trial,track.accuracy,color=color,lw=1.9)
            for _,segment in track.groupby("segment"):
                c.plot(segment.Trial,segment.dmfc,color=color,lw=1.9)
        for ax in (b,c):
            ax.set_xlim(*limits)
            ax.axvline(intro,color="#90969b",lw=.74,ls="--")
        b.set(ylim=(80,101.5),yticks=[80,100])
        b.tick_params(bottom=False,labelbottom=False)
        c.set(ylim=(0,1.55),yticks=[0,1.5],
              xticks=[0,600,1200,1800] if day==1 else [2000,2500,3000])
        c.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"+{x:,.0f}" if x>0 else "0"))
    fig.supxlabel("Trials relative to first novel exposure",fontsize=9)
    fig.legend(handles=[Line2D([],[],color=color,lw=1.9,label=name)
                        for color,name in zip(colors.values(),("Familiar","Novel"),strict=True)],
               loc="upper right",ncols=2,fontsize=8,handlelength=1.4)
    return fig
