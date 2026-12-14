"""Plot recorded outputs, recomputing only the nominal force traces."""
import csv
from search import OUT, design, save
from confirm import CASES, start
from mechanics import follow
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, GRAY, GRID = "#142D40", "#4A6476", "#D9E4E9"
BLUE, GREEN, RUST = "#2D5A9C", "#00776F", "#B44924"
plt.rcParams.update({"font.family":"DejaVu Sans", "axes.labelcolor":INK, "text.color":INK,
                     "xtick.color":GRAY, "ytick.color":GRAY, "axes.edgecolor":GRID,
                     "axes.spines.top":False, "axes.spines.right":False, "axes.axisbelow":True,
                     "grid.color":GRID, "grid.linewidth":.7, "legend.frameon":False,
                     "font.size":10.5, "axes.titleweight":"bold", "axes.titlepad":14,
                     "axes.labelpad":7, "lines.linewidth":2.1})


def read(name,**where):
    with (OUT/name).open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in where.items())]


def vals(rows,key):
    return np.array([float(r[key]) for r in rows])


def traces():
    # Plot samples are not used in the contact or peak-force tests.
    output = []
    for label,group in (("fixed","fixed"),("middle","bilayer")):
        cfg=design(group,*CASES["middle"],n=32,rtol=2e-7,resolution=40)
        init,_=start(cfg)
        per,history=follow(cfg,init["theta"],.02,19,trace=True)
        for v in history:
            output.append(dict(label=label,periods=v["tau"]*19/(2*np.pi),
                               force_uN=v["force_uN"],stage=v["stage"]))
        ref=read("verified.csv",label="middle",n=32)[0]
        field="motion" if label=="middle" else "fixed_motion"
        np.testing.assert_allclose(max(v["peak_uN"] for v in per[:3]),float(ref[field]),atol=1e-6)
    save("forces.csv",output)


def plot():
    fig, ((a,b),(c,d))=plt.subplots(2,2,figsize=(13.2,8.6))
    fig.subplots_adjust(left=.085,right=.974,top=.785,bottom=.095,wspace=.31,hspace=.61)
    fig.text(.055,.923,"Lower guide load with continuous contact after switch-off",
             fontsize=18,weight="bold")
    fig.text(.055,.873,"Nonlinear simulations    /    A/L = 0.02    /    Ω = 19    /    k = 20    /    T = viscous time scale",
             color=GRAY,fontsize=11.5)
    a.set_title("A    Delivery load and time to switch-off",loc="left")
    data=read("verified.csv",n=96)
    a.axhline(float(data[0]["fixed_guide"]),color=BLUE,ls="--",lw=1.6)
    a.text(7.5,601,"Original fixed rod   578 µN",ha="center",color=BLUE)
    for name,color,marker,offset in (("fastest_grid",GRAY,"o",(12,0)),
                                     ("early",GREEN,"o",(10,10)),("middle",GREEN,"o",(12,9)),
                                     ("late",GREEN,"o",(12,-4)),("low_guide",GRAY,"o",(-34,13))):
        row=next(v for v in data if v["label"]==name)
        x,y=float(row["switch"]),float(row["guide"])
        a.scatter(x,y,color=color,s=65,marker=marker,zorder=3)
        a.annotate(f"{y:.0f}",(x,y),xytext=offset,textcoords="offset points",color=color,weight="bold")
    a.plot([],[],"o",ms=7,color=GREEN,label="Original wet properties")
    a.plot([],[],"o",ms=7,color=GRAY,label="Other wet properties")
    a.set(xlim=(0,16),ylim=(100,650),xlabel="Time from first wetting to switch-off  /  T",
          ylabel="Peak guide reaction (µN)",xticks=[0,2,4,6,8,10,12,14,16])
    a.legend(loc="center right",fontsize=9.5)
    a.grid(axis="y")
    b.set_title("B    Tip force after switching off at 4T",loc="left")
    for group,color,ls,lw in (("fixed",BLUE,"-",2.8),("middle",GREEN,"--",2.0)):
        rows=read("forces.csv",label=group)
        b.plot(vals(rows,"periods"),vals(rows,"force_uN"),color=color,ls=ls,lw=lw,
               label="Original fixed rod" if group=="fixed" else "11% bilayer")
    b.axvline(3,color=GRAY,lw=1,ls=":")
    for x,label in [(1.5,"Moving surface"),(4.5,"Transverse load")]:
        b.text(x,26.5,label,ha="center",color=GRAY,fontsize=9.5)
    b.set(xlim=(0,6),ylim=(0,29),xlabel="Periods since switch-off",ylabel="Normal reaction (µN)")
    b.grid(axis="y")
    b.legend(loc="lower right",fontsize=9,handlelength=2.8)
    c.set_title("C    Minimum force with the 11% bilayer",loc="left")
    rows=read("drift.csv",label="middle",de=0)
    grid=vals(rows,"floor").reshape(5,5)
    cmap=LinearSegmentedColormap.from_list("force",["#E3F2EF",GREEN])
    c.imshow(grid,cmap=cmap,aspect="auto",origin="lower")
    for i,j in np.ndindex(grid.shape):
        z=grid[i,j]
        c.text(j,i,f"{z:.2f}" if z else "Gap",ha="center",va="center",weight="bold",
               color="white" if z>.77 else (INK if z else RUST))
    labels=["−10","−5","0","+5","+10"]
    c.set_xticks(range(5),labels)
    c.set_yticks(range(5),labels)
    c.set_xlabel("Uptake half-time error (%)")
    c.set_ylabel("Switch-off time error (%)")
    c.set_xticks(np.arange(.5,4),minor=True)
    c.set_yticks(np.arange(.5,4),minor=True)
    c.grid(which="minor",color="white",lw=1.2)
    c.tick_params(which="both",length=0,pad=6)
    c.text(.98,1.04,"µN",ha="right",transform=c.transAxes,color=GRAY)
    d.set_title("D    Strain tolerance at 4T",loc="left")
    x=np.arange(3)
    for rows,offset,color,key,label in (
            (read("tolerance.csv"),-.15,GREEN,"fixed","Original fixed rod"),
            (read("tolerance.csv"),.15,RUST,"matched","10.88% matched rod")):
        margins=[]
        for de in (-.005,0.,.005):
            margins.append(min(min(float(r[key+"_"+s])-float(r[s]) for s in ("motion","load"))
                               for r in rows if float(r["de"])==de))
        d.bar(x+offset,margins,.28,color=color,label=label)
        for xy,y in zip(x+offset,margins):
            d.text(xy,y+(.025 if y>0 else -.025),f"{y:.2f}",color=color,fontsize=9.5,
                   va="bottom" if y>0 else "top",ha="center",weight="bold")
    d.axhline(0,color=INK,lw=1.)
    d.grid(axis="y")
    d.set_xticks(x,["−0.5","0","+0.5"])
    d.set(xlabel="Relative error in 10.88% strain (%)",ylabel="Smallest peak-force margin (µN)",
          ylim=(-.47,1.25))
    d.legend(loc="lower left",fontsize=9.5)
    fig.savefig(OUT/"optimization.png",dpi=160,bbox_inches="tight",pad_inches=.17)
    plt.close(fig)


if __name__=="__main__":
    traces()
    plot()
