import numpy as np
import pandas
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from matplotlib.ticker import LogLocator
import Coursework_Formulation_Model_Group13 as Model   # <- your model file (no spaces in the filename)

################### Settings you may want to change ###################

t_end = Model.Time_max          # s, taken from your model file (currently 100 s)
n_t = 200

# Panel 2: times at which the PSD is shown
t_snap = [0, 5, t_end]

# Panel 3: cases (base case comes from Model)
T_base, c_base = Model.Temp_initial, Model.c_initial
T_high = T_base + 5             # degC, "increased temperature" case
c_high = c_base + 2            # g/kg, "increased initial concentration" case

T_scan = np.linspace(0, 50, 30)           # degC, x axis of panel (d)
fines_levels = [1e-6, 0.01, 0.05]         # allowed fines fractions (by number); 1e-6 stands in for "0 %"
fines_labels = ["0 % fines", "1 % fines", "5 % fines"]
fines_cols = ["tab:green", "tab:orange", "tab:red"]

# Experimental data
data = pandas.read_csv(r"C:/Users/paddy/Documents/GitHub/Formulation_Coursework/SoF-Coursework-26-27-KineticData.csv")
S_exp = data["Supersaturation [-]"].values
G_exp = data["Growth rate [μm s^{-1}]"].values
J_exp = data["Nucleation rate [s^{-1} kg^{-1}]"].values

# Panel (a) equation positions, in axes fractions: (0, 0) = Left bottom, (1, 1) = right top
eq_G_pos = (0.97, 0.30)
eq_J_pos = (0.7, 0.65)

################### Helper functions (new, wrap your solvers) ###################

def run_fd(c0, T): 
    Model.c_star = Model.Solubility(T)  
    Z0 = np.append(Model.f0, c0)
    t = np.linspace(0, t_end, n_t)
    sol = solve_ivp(Model.Fin_diff_solver, (0, t_end), Z0, t_eval=t,
                    args=(Model.c_star, Model.Length_array, Model.Length_Bin))
    return sol.t, sol.y[:-1, :], sol.y[-1, :]

def run_mom(c0, T):
    Model.c_star = Model.Solubility(T)
    Z0 = [Model.m0_initial, Model.m1_initial, Model.m2_initial,
          Model.m3_initial, Model.m4_initial, c0]
    t = np.linspace(0, t_end, n_t)
    sol = solve_ivp(Model.MoM_Solver, (0, t_end), Z0, t_eval=t, method="LSODA",
                    rtol=1e-8, atol=1e-8)
    return sol.t, sol.y

################### Figure ###################

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9,
                     "axes.labelsize": 9.5, "axes.titlesize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "legend.fontsize": 8, "legend.title_fontsize": 8})
fig, ax = plt.subplots(2, 2, figsize=(7, 5), constrained_layout=True)

# ---------- 1. Kinetic models vs experimental data ----------
S_fine = np.linspace(1.0001, S_exp.max(), 300)
G_model = np.array([Model.Growth_rate(s) for s in S_fine])
J_model = np.array([Model.Nucleation_rate(s) for s in S_fine])

a1 = ax[0, 0]
a1b = a1.twinx()
a1.plot(S_fine, G_model, "b-")
a1.plot(S_exp, G_exp, "bo", ms=3)
a1b.plot(S_fine, J_model, "r-")
a1b.plot(S_exp, J_exp, "rs", ms=3)
a1b.set_yscale("log")
a1b.yaxis.set_major_locator(LogLocator(numticks=4))   # fewer, shorter right-hand ticks
a1.set_xlabel("Supersaturation, S [-]")
a1.set_ylabel(r"Growth [$\mu$m s$^{-1}$]", color="b", labelpad=2)
a1b.set_ylabel(r"Nucleation [s$^{-1}$ kg$^{-1}$]", color="r", labelpad=2)
a1.tick_params(axis="y", colors="b", pad=1)
a1b.tick_params(axis="y", colors="r", pad=1)
a1.legend(handles=[Line2D([0], [0], color="k", ls="-"),
                   Line2D([0], [0], color="k", marker="o", ls="", ms=3)],
          labels=["Model", "Experiment"], loc="lower right",
          handlelength=1.2, borderpad=0.3, labelspacing=0.3, framealpha=0.7)
a1.set_title("(a) Kinetics")
eq_G = r"$G = k_1\,(S-1)^{k_2}$"
eq_J = r"$J = A\,\exp\!\left(-\dfrac{B}{(\ln S)^{2}}\right)$"
bbox = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7)
a1.text(*eq_J_pos, eq_J, transform=a1.transAxes, ha="right", va="bottom", color="r", bbox=bbox)
a1.text(*eq_G_pos, eq_G, transform=a1.transAxes, ha="right", va="bottom", color="b", bbox=bbox)


# ---------- 2. Reference PSD evolution + MoM mean lengths ----------
t_fd, f_arr, c_fd = run_fd(c_base, T_base)
t_m, Ymom = run_mom(c_base, T_base)
c_mom = Ymom[5]
L = Model.Length_array
mean_mom = Ymom[1] / Ymom[0]          # number-weighted mean length from MoM

a2 = ax[0, 1]
cols = plt.cm.viridis(np.linspace(0, 0.9, len(t_snap)))
for ts, col in zip(t_snap, cols):
    i = np.argmin(np.abs(t_fd - ts))
    a2.plot(L, f_arr[:, i], color=col, label=f"t = {t_fd[i]:.0f} s")
    a2.axvline(mean_mom[i], color=col, ls=":")

a2.set_xlim(0, 250)
mask = L <= 250
a2.set_ylim(0, 1.05 * f_arr[mask, :].max())

a2.set_xlabel(r"Crystal length, L [$\mu$m]")
a2.set_ylabel(r"number density, n [# $\mu$m$^{-1}$ kg$^{-1}$]")
handles, labels = a2.get_legend_handles_labels()
handles += [Line2D([0], [0], color="k", ls=":")]
labels += [r"MoM"]
a2.legend(handles, labels, loc = "upper right")
a2.set_title("(b) Reference case PSD")

# ---------- 3. Liquid concentration: base, higher T, higher c0 ----------
a3 = ax[1, 0]
cases = [("Base", c_base, T_base, "k"),
         (f"T = {T_high} °C", c_base, T_high, "tab:red"),
         (f"c$_0$ = {c_high} g/kg", c_high, T_base, "tab:blue")]
for name, c0, T, col in cases:
    t_c, _, c_t = run_fd(c0, T)
    a3.plot(t_c, c_t, color=col, label=name)
    a3.axhline(Model.Solubility(T), color=col, ls="--", lw=0.8)
a3.set_xlabel("Time [s]")
a3.set_ylabel(r"Concentration [g kg$^{-1}$]")
a3.legend(title="dashed = solubility")
a3.set_title("(c) Liquid phase")
a3.set_xlim(0, t_end)
# ---------- 4. Yield vs T for different c0, with fines constraint ----------
# Fines = crystals nucleated during the batch. Growth is size-independent, so
# nuclei always remain smaller than the seeds. Fines fraction (by number) =
# (m0_final - m0_initial)/m0_final.
a4 = ax[1, 1]
def fines_fraction(c0, T):
    t_s, Y = run_mom(c0, T)
    return (Y[0, -1] - Y[0, 0]) / Y[0, -1]

def c0_limit(T, level, n_iter=14):
    # Largest initial concentration at temperature T that keeps fines <= level (bisection)
    c_sat = Model.Solubility(T)
    lo, hi = c_sat, c_sat * S_exp.max()          # fines = 0 at S = 1; upper bound at max measured S
    if fines_fraction(hi, T) <= level:
        return hi                                   # constraint never reached within the bracket
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if fines_fraction(mid, T) <= level:
            lo = mid
        else:
            hi = mid
    return lo

a4 = ax[1, 1]
a4.plot(T_scan, Model.Solubility(T_scan), "k-", label=r"Solubility, c$^*$")
linestyles = ["--", "-.", ":"]
for level, lab, col, ls in zip(fines_levels, fines_labels, fines_cols, linestyles):
    c_lim = np.array([c0_limit(T, level) for T in T_scan])
    a4.plot(T_scan, c_lim, color=col, ls=ls, lw=1.5, label=lab)
a4.set_xlabel("Temperature [°C]")
a4.set_ylabel(r"Concentration [g kg$^{-1}$]")
a4.legend(handlelength=1.2, borderpad=0.3, labelspacing=0.3, framealpha=0.7)
a4.set_title("(d) Solubility and fines limits")

plt.savefig("figure.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.show()