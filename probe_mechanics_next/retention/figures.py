"""Two figures from the saved simulation records. No fitting or smoothing."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from section import state, F0
from verify import BUDGET

OUT = Path(__file__).parent / "results"
INK, MUTED, GRID = "#182F42", "#526777", "#DBE4E9"
FIX, BI, TEAL, GOLD = "#245C95", "#B64628", "#077E72", "#E6AE45"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10.5, "text.color":INK,
                     "axes.edgecolor":GRID, "axes.labelcolor":INK, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.titleweight":"bold", "axes.titlepad":14,
                     "xtick.color":MUTED, "ytick.color":MUTED, "axes.axisbelow":True,
                     "legend.frameon":False, "grid.color":GRID, "grid.linewidth":.7,
                     "lines.linewidth":2.1, "axes.labelpad":7, "legend.fontsize":9.5})


def read(name, **filters):
    with (OUT/name).open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in filters.items())]


def col(rows, name):
    return np.array([float(r[name]) for r in rows])


def heading(fig, title, caption):
    fig.text(.064, .925, title, fontsize=18, fontweight="bold")
    fig.text(.064, .869, caption, fontsize=11, color=MUTED)


def save(fig, name):
    fig.savefig(OUT/(name+".png"), dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def window():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.85), gridspec_kw={"width_ratios":[1., 1.48]})
    fig.subplots_adjust(left=.085, right=.985, bottom=.26, top=.73, wspace=.34)
    heading(fig, "Continuous contact depends on both preload and motion rate",
            "Matched wet rods   /   6.5 mm length   /   25 µN comparison budget   /   normal contact only")
    a.set_title("A    Linear, quasistatic limit", loc="left")
    rigidity, c = state("fixed", np.inf)
    cap = BUDGET/(F0*1e6)*(1/(3*rigidity)+1/20)
    amp = np.linspace(0, cap/2, 200)
    a.fill_between(amp, amp, cap-amp, color="#C8E8DF")
    a.plot(amp, amp, color=TEAL, ls="--", label="Contact lost at equality")
    a.plot(amp, cap-amp, color=TEAL, label="Force budget reached")
    a.text(.003, .066, "Within both limits", color="#055B51", weight="bold", fontsize=10)
    a.text(.041, .083, "Over budget", color=MUTED, ha="center", fontsize=9.5)
    a.text(.040, .012, "Detachment", color=MUTED, ha="center", fontsize=9.5)
    a.scatter([.01,.02,.04], [c/2-.2]*3, color=INK, s=41, edgecolor="white",
              zorder=5, label="Wet rod, small-angle estimate")
    a.set(xlim=(0,.056), ylim=(0,.102), xlabel="Target amplitude  A/L",
          ylabel="Free tip offset  δ/L", xticks=np.arange(0,.055,.01))
    a.grid(axis="y")
    a.legend(loc="upper left", bbox_to_anchor=(-.02,-.26), borderaxespad=0)
    a.text(.98, .94, "k = 20", transform=a.transAxes, ha="right", fontsize=10)
    b.set_title("B    Nonlinear response in motion cycle 3", loc="left")
    data = read("saturated.csv")
    omega = sorted({int(r["omega"]) for r in data})
    grid = np.zeros((6, len(omega)))
    for r in data:
        i = (0 if r["k"]=="20" else 3)+[.01,.02,.04].index(float(r["amplitude"]))
        j = omega.index(int(r["omega"]))
        grid[i, j] = int(float(r["peak_uN"]) > BUDGET)+2*int(float(r["min_uN"]) <= 0)
    colors = [TEAL, GOLD, "#A7BDCE", "#963E2D"]
    b.imshow(grid, cmap=ListedColormap(colors), vmin=-.5, vmax=3.5, aspect="auto")
    b.set_xticks(range(len(omega)), omega)
    b.set_yticks(range(6), [f"{k}     {v:.2f}" for k in (20, 60) for v in (.01,.02,.04)])
    b.set_xticks(np.arange(.5,len(omega)-1), minor=True)
    b.set_yticks(np.arange(.5,5), minor=True)
    b.grid(which="minor", color="white", lw=1.3)
    b.axhline(2.5, color="white", lw=4)
    b.tick_params(which="both", length=0, pad=6, labelsize=10)
    b.text(-.015, 1.01, "k       A/L", transform=b.transAxes, ha="right", color=MUTED, fontsize=9)
    b.set_xlabel("Dimensionless frequency  Ω  (sampled values)")
    for edge in b.spines.values():
        edge.set_visible(False)
    labels = ["Within both limits", "Over budget only", "Contact lost only", "Both limits failed"]
    b.legend(handles=[Patch(facecolor=colors[i], label=labels[i]) for i in np.unique(grid).astype(int)],
             bbox_to_anchor=(.5,-.32), loc="upper center", ncol=3, borderaxespad=0, columnspacing=1.1,
             handlelength=1.2, handleheight=1.1)
    b.text(.5, -.49, "Each run starts at the same wet equilibrium for its support stiffness.",
           ha="center", transform=b.transAxes, color=MUTED, fontsize=9.5)
    save(fig, "window")


def comparison():
    fig, axes = plt.subplots(2, 2, figsize=(13., 8.6))
    fig.subplots_adjust(left=.09, right=.98, bottom=.09, top=.775, hspace=.65, wspace=.29)
    heading(fig, "Lower guide load comes with longer loss of contact",
            "Unilateral simulations   /   k = 20   /   A/L = 0.02   /   Ω = 19 unless indicated   /   3 motion cycles per trial")
    a,b,d,e = axes.flat
    a.set_title("A    Peak reaction at the central support", loc="left")
    rows = read("delivery.csv", scenario="nominal", off_age=1, k=20)
    order = ["fixed", "bilayer", "straight", "symmetric"]
    values = [next(float(r["guide_uN"]) for r in rows if r["group"]==g) for g in order]
    a.barh(range(4), values, height=.55, color=[FIX, BI, MUTED, MUTED])
    a.set_yticks(range(4), ["Fixed", "Bilayer", "Straight", "Symmetric"])
    for i, v in enumerate(values):
        a.text(v+10, i, f"{v:.1f}" if v else "0", va="center", weight="bold")
    a.set(xlim=(0,672), xlabel="Transverse guide reaction (µN)")
    a.invert_yaxis()
    a.grid(axis="x")
    b.set_title("B    Time detached after switch-off", loc="left")
    paired = read("paired.csv", stage="motion", k=20, amplitude=.02, omega=19)
    for i, (g, color) in enumerate((("fixed",FIX),("bilayer",BI))):
        x = np.arange(3)+.34*(i-.5)
        v = col(paired, g+"_detached")*100
        b.bar(x, v, width=.32, color=color)
        for j, height in zip(x,v):
            b.text(j, height+3, f"{height:.1f}%" if height else "0%", color=color,
                   ha="center", weight="bold", fontsize=10)
            if height == 0:
                b.plot(j, 0, "_", color=color, ms=17, mew=3, clip_on=False, zorder=3)
    b.set(ylim=(0,116), yticks=[0,25,50,75,100], ylabel="Detached time (%)",
          xlabel="Switch-off time since first wetting  /  t₅₀")
    b.set_xticks(range(3), ["0.5","1","2"])
    b.grid(axis="y")
    d.set_title("C    Gap after switch-off at one half-time", loc="left")
    for group,color in (("bilayer",BI),("fixed",FIX)):
        rows = read("traces.csv", group=group, contact="unilateral")
        gap = np.maximum(0.,col(rows,"target_um")-col(rows,"y_um"))
        t = col(rows,"tau")*19/(2*np.pi)
        d.plot(t,gap,color=color,label=group.title())
    d.axvline(3,ls="--",color=MUTED,lw=1)
    d.text(1.5,365,"Moving surface",ha="center", color=MUTED, fontsize=9.5)
    d.text(4.5,365,"Transverse load",ha="center", color=MUTED, fontsize=9.5)
    d.set(xlim=(0,6), ylim=(-15,410), ylabel="Normal gap (µm)", xlabel="Periods since switch-off")
    d.legend(loc="center right")
    d.grid(axis="y")
    e.set_title("D    Effect of waiting longer with the bilayer", loc="left")
    for w, color, marker in ((19, BI, "o"), (25, TEAL, "s")):
        rows = read("waiting.csv",omega=w)
        x = col(rows, "off_age")
        y = col(rows,"detached")*100
        e.plot(x,y,color=color,marker=marker,ms=4,label=f"Ω = {w}")
    e.annotate("First sampled zero at 6 t₅₀", xy=(6,0), xytext=(6,55), color=BI,
               arrowprops=dict(arrowstyle="->", color=BI, lw=1.15),fontsize=9.5)
    e.set(xlim=(0,16.3), ylim=(-5,108), xticks=range(0,17,2), yticks=[0,25,50,75,100],
          ylabel="Detached time (%)", xlabel="Switch-off time since first wetting  /  t₅₀")
    e.grid(axis="y")
    e.legend(loc="upper right", ncol=2)
    save(fig, "comparison")


if __name__ == "__main__":
    window()
    comparison()
