"""Draw a native-scale six-track overview without scene screenshots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(d,path):
    main=d["main_streaming"]
    common=d["stress"]["matched_macro"]
    plaza=d["stationary_solar_three_seed"]["Vertical Canny displacement (px) ↓"]
    tartan=d["open_world"]["tartanair_macro"]
    specs=[
      ("Static revisit","4 matched scenes × 3 seeds","ROI-LPIPS  ↓",
       {k:v["metrics"]["roi_lpips"]["mean"] for k,v in main["Static"].items()}),
      ("Dynamic rigid and ghosting","4 matched scenes × 3 seeds","MOR-LPIPS  ↓",
       {k:v["metrics"]["mor_lpips"]["mean"] for k,v in main["Dynamic"].items()}),
      ("Off-screen state edits","4 matched scenes × 3 seeds","SAR AP  ↑",
       {k:v["metrics"]["sar_localization_ap"]["mean"] for k,v in main["State"].items()}),
      ("Retrieval stress","3 common scenes · strict non-anchor","ROI-LPIPS  ↓",
       {k:v["roi_lpips"] for k,v in common.items()}),
      ("Stationary jitter and exposure","22 locked doorway pairs × 3 seeds","Vertical edge distance, px  ↓",
       {"Bare":plaza["Bare"]["mean"],"ProxyMem":plaza["Default"]["mean"],
        "Tuned handoff":plaza["P-W90-R30"]["mean"]}),
      ("Open-world zero-shot","18 sequences · 16 TartanAir environments","ROI-LPIPS  ↓",
       {k:v["roi_lpips"] for k,v in tartan.items()}),
    ]
    theme="#14242e"
    fig, axes=plt.subplots(2,3,figsize=(15.5,8.65),dpi=170)
    fig.patch.set_facecolor("#f5f7fa")
    fig.text(.05,.942,"CWM-MemBench",fontsize=29,fontweight="bold",color=theme)
    fig.text(.051,.904,"Long-horizon memory across six tracks",fontsize=13,color="#435967")
    for i,(ax,(title,coverage,xlabel,values)) in enumerate(zip(axes.flat,specs,strict=True),1):
        ax.set_facecolor("#f5f7fa")
        display={"Explicit 3D Warp":"3D Warp","MicroBlock-2×2":"MicroBlock 2×2"}
        ordered=list(values)[::-1]
        ax.barh([display.get(k,k) for k in ordered],[values[k] for k in ordered],height=.61,
                color=["#068375" if k=="ProxyMem" else "#425b8e" if k=="Tuned handoff" else "#7b91af" for k in ordered],
                zorder=3)
        xmax=max(values.values())
        ax.set_xlim(0,xmax*1.24)
        for idx,key in enumerate(ordered):
            ax.text(values[key]+xmax*.026,idx,f"{values[key]:.3f}",ha="left",va="center",fontsize=9,color=theme)
        ax.set_title(f"{i:02d}  {title}",loc="left",fontsize=12.2,fontweight="bold",color=theme,pad=29)
        ax.text(0,1.025,coverage,transform=ax.transAxes,ha="left",va="bottom",fontsize=9,color="#435967")
        ax.set_xlabel(xlabel,fontsize=9,color=theme,labelpad=3)
        ax.tick_params(axis="both",labelsize=8,length=0)
        ax.grid(axis="x",color="#d9e2e9",linewidth=.65,zorder=0)
        for side in ("top","right","left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#abbac6")
    fig.subplots_adjust(left=.117,right=.966,bottom=.125,top=.808,wspace=.69,hspace=.64)
    fig.text(.051,.052,"Each panel uses its original units and a matched archive subset. Coverage, other metrics, and the four-step reference are in leaderboard.json.",
             fontsize=9,color="#435967")
    fig.savefig(path,facecolor=fig.get_facecolor())
    plt.close(fig)
