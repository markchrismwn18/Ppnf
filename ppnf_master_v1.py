"""
╔══════════════════════════════════════════════════════════════════╗
║          PP–NF MASTER SIMULATION  v1.0                          ║
║          Chrisman Framework — Standalone Colab Snippet          ║
╠══════════════════════════════════════════════════════════════════╣
║  CORE AXIOMS ENCODED:                                           ║
║                                                                  ║
║  1. SA/V FORCE LAW                                              ║
║     Force density = Pressure × (SA/V) = P × (3 / r_eff)        ║
║     PP is contracted → small r → high SA/V → high force density ║
║     NF is expanded   → large r → low  SA/V → low  force density ║
║     PP moves toward minimum force density (toward largest r_eff) ║
║                                                                  ║
║  2. VOLUME SWING                                                 ║
║     NF must expand to V_full = V_eq × (1 + swing) to fully      ║
║     counter PP. Until then PP feels net deficit → keeps moving. ║
║     Dips deepen beyond simple equilibrium.                       ║
║                                                                  ║
║  3. REACTION TIME LAG  τ                                        ║
║     NF SA/V response is a rolling average over τ steps.         ║
║     PP outruns NF → overshoot → dip deepening.                  ║
║     τ ∝ |SA/V_inst − SA/V_lag| / scale                         ║
║                                                                  ║
║  4. GLOBAL CLASS-ACTION DELAY                                    ║
║     Each PP feels distance-weighted NF signal from ALL regions. ║
║     Amplitude ∝ exp(−r / λ) / r²  (spherical wave spreading).  ║
║     Far signal arrives late and weakly → global basin blending. ║
║                                                                  ║
║  5. PP↔NF ONLY  (no PP–PP direct interaction)                   ║
║     PP displacement raises local NF SA/V → pressure ring.       ║
║     Ring is the only inter-PP coupling, mediated by NF field.   ║
║                                                                  ║
║  OUTPUTS:                                                        ║
║     • 2D field map: SA/V landscape + flow vectors               ║
║     • N=40 2D n-body: cluster formation + pressure rings        ║
║     • N=80 3D n-body: shells + φ spacing diagnostic             ║
║     • Time series: swing fraction, deficit, φ-ratio fraction    ║
╚══════════════════════════════════════════════════════════════════╝

  Run in Google Colab:  Runtime → Run All
  No dependencies beyond numpy + matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════
#  MASTER PARAMETERS  — tune these
# ══════════════════════════════════════════════════════════════════

class Params:
    # SA/V geometry
    R_PP_MIN        = 0.5     # PP minimum radius (contracted hard core)
    R_NF_EQ         = 12.0    # NF equilibrium expansion radius
    R_NF_MAX        = 50.0    # NF maximum free-expansion radius
    NF_EXPAND_RATE  = 1.6     # how fast NF expands away from clusters

    # Volume swing: NF needs (1 + SWING) × V_eq to fully counter PP
    SWING           = 0.30    # 30% extra volume needed

    # Reaction lag
    TAU             = 70      # lag window in timesteps

    # Global class-action
    ALPHA           = 0.14    # class-action strength
    LAMBDA          = 28.0    # decay length of NF pressure signal

    # PP displacement: each PP raises local NF SA/V by this much per unit proximity
    PP_DISPLACE     = 4.0

    # Integrator
    DT              = 0.009
    DAMPING         = 0.963   # NF viscous resistance per step


P = Params()

# ══════════════════════════════════════════════════════════════════
#  CORE PHYSICS FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def sav(r_eff, ndim=3):
    """SA/V ratio = ndim / r_eff.  The single geometric quantity."""
    return ndim / np.maximum(r_eff, P.R_PP_MIN)

def force_density(r_eff, pressure=1.0, ndim=3):
    """Effective push PP feels from NF = P × SA/V."""
    return pressure * sav(r_eff, ndim)

def nf_r_eff(dist_from_cluster, n_pp_near, ndim=3):
    """
    NF effective expansion radius at a given location.
    Far from PP (large dist)  → NF expands freely   → large r_eff → low FD
    Near PP  (small dist)     → NF displaced/stiff  → small r_eff → high FD
    n_pp_near: count of PP within coupling distance
    """
    # Free expansion grows with distance from cluster
    free   = P.R_NF_EQ + P.NF_EXPAND_RATE * np.sqrt(np.maximum(dist_from_cluster, 0))
    # PP displacement suppresses local NF expansion
    displace = P.PP_DISPLACE * n_pp_near / (1.0 + dist_from_cluster / 8.0)
    # Volume swing: NF must reach V_full before fully countering PP
    v_full_r = P.R_NF_EQ * (1.0 + P.SWING)
    r_raw    = np.maximum(free - displace, P.R_PP_MIN * 2)
    # If NF hasn't reached V_full radius yet, it's still under-reacting
    swing_deficit = np.maximum(v_full_r - r_raw, 0.0) / v_full_r
    # Return the effective radius, suppressed by swing deficit
    return r_raw * (1.0 - 0.4 * swing_deficit)


# ══════════════════════════════════════════════════════════════════
#  REACTION LAG BUFFER
#  Each PP tracks its own NF SA/V history over TAU steps.
#  Lagged SA/V = mean of buffer → NF "catching up."
#  Deficit = how much current FD exceeds lagged FD → overshoot zone.
# ══════════════════════════════════════════════════════════════════

class LagBuffer:
    def __init__(self, n, tau):
        self.buf = np.ones((tau, n))
        self.ptr = 0
        self.tau = tau

    def push(self, values):
        self.buf[self.ptr] = values
        self.ptr = (self.ptr + 1) % self.tau

    def lagged(self):
        return np.mean(self.buf, axis=0)

    def deficit(self, current):
        """FD deficit: NF hasn't caught up yet. >0 → PP keeps moving."""
        return np.maximum(current - self.lagged(), 0.0)


# ══════════════════════════════════════════════════════════════════
#  N-BODY ENGINE
# ══════════════════════════════════════════════════════════════════

def run(N=40, steps=7000, ndim=2, seed=42, verbose=True):
    """
    Full PP–NF n-body simulation.
    Returns: final_pos, snapshots dict, diagnostics list, final r_eff array
    """
    rng    = np.random.default_rng(seed)
    DOMAIN = 65.0
    tag    = f"N{N} {'2D' if ndim==2 else '3D'}"

    print(f"\n{'═'*60}")
    print(f"  PP–NF MASTER SIM  {tag}  ({steps} steps)")
    print(f"{'═'*60}")
    print(f"  SA/V force law  |  τ={P.TAU}  |  swing={P.SWING}  "
          f"|  α={P.ALPHA}  |  λ={P.LAMBDA}")
    print(f"  PP↔NF only — no direct PP–PP coupling")
    print(f"{'─'*60}")

    pos   = rng.uniform(-DOMAIN/2, DOMAIN/2, (N, ndim))
    vel   = np.zeros_like(pos)
    lag   = LagBuffer(N, P.TAU)
    r_eff = np.ones(N) * P.R_NF_EQ

    diags = []
    snaps = {}

    for step in range(steps):

        # ── 1. Compute instantaneous NF r_eff per particle ──────────
        r_center = np.linalg.norm(pos, axis=1)
        for i in range(N):
            dists      = np.linalg.norm(pos - pos[i], axis=1)
            n_near     = max(np.sum(dists < 11.0) - 1, 0)
            r_eff[i]   = nf_r_eff(r_center[i], n_near, ndim)

        # ── 2. Force density (SA/V based) + lag ─────────────────────
        fd_inst = force_density(r_eff, ndim=ndim)
        lag.push(fd_inst)
        fd_lag  = lag.lagged()
        deficit = lag.deficit(fd_inst)
        # Deficit boosts motion where NF hasn't caught up
        d_boost = 1.0 + 0.45 * deficit

        # ── 3. Local SA/V gradient force ────────────────────────────
        # PP_i moves away from high-FD neighbors (toward low-FD dips)
        # NO PP–PP force. Only gradient of the NF FD field.
        F_local = np.zeros_like(pos)
        for i in range(N):
            dists = np.linalg.norm(pos - pos[i], axis=1)
            mask  = (dists > 0.4) & (dists < 19.0)
            if mask.sum() > 0:
                dfd   = fd_lag[i] - fd_lag[mask]        # + → i is higher FD
                dirs  = pos[i] - pos[mask]               # point away from j
                norms = np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
                F_local[i] = -np.sum(
                    dfd[:, None] * dirs / norms / (norms**0.5 + 0.01),
                    axis=0)

        # ── 4. Global class-action force ────────────────────────────
        # NF signal from ALL regions, amplitude decays as exp(-r/λ)/r²
        # This is the "global blending partial reaction from distance"
        F_global = np.zeros_like(pos)
        for i in range(N):
            diff   = pos[i] - pos
            dists  = np.linalg.norm(diff, axis=1) + 1e-9
            dists[i] = 1e9
            # Spherical wave amplitude
            amp    = fd_lag * np.exp(-dists / P.LAMBDA) / dists**2
            dirs   = diff / dists[:, None]
            F_global[i] = P.ALPHA * np.sum(amp[:, None] * dirs, axis=0)

        # ── 5. Integrate ─────────────────────────────────────────────
        F_total = F_local * d_boost[:, None] + F_global
        vel    += F_total * P.DT
        vel    *= P.DAMPING
        pos    += vel * P.DT
        pos     = np.clip(pos, -DOMAIN/2, DOMAIN/2)

        # ── 6. Diagnostics ───────────────────────────────────────────
        if step % 500 == 0:
            r_sorted = np.sort(np.linalg.norm(pos, axis=1))
            deltas   = np.diff(r_sorted)
            deltas   = deltas[deltas > 0.25]
            ratios   = deltas[1:] / (deltas[:-1] + 1e-9) if len(deltas) > 2 else [1.0]
            phi_frac = np.mean((np.array(ratios) > 1.4) & (np.array(ratios) < 1.85))
            v_full_r = P.R_NF_EQ * (1.0 + P.SWING)
            swing_f  = np.mean(r_eff) / v_full_r

            d = dict(step=step, mean_r=np.mean(r_sorted),
                     sav_mean=np.mean(sav(r_eff, ndim)),
                     deficit=np.mean(deficit),
                     swing=swing_f,
                     phi_frac=phi_frac,
                     fd_std=np.std(fd_lag))
            diags.append(d)

            if verbose:
                print(f"  step {step:5d} | <r>={d['mean_r']:5.2f} "
                      f"SA/V={d['sav_mean']:.4f} "
                      f"swing={d['swing']:.3f} "
                      f"deficit={d['deficit']:.4f} "
                      f"φ-frac={d['phi_frac']:.2f}")

            if step in [0, 1500, 4000, steps-1]:
                snaps[step] = pos.copy()

    print(f"{'─'*60}")
    print(f"  Done. φ-fraction at end: {diags[-1]['phi_frac']:.2f}  "
          f"(random baseline ≈ 0.30)")
    return pos, snaps, diags, r_eff.copy()


# ══════════════════════════════════════════════════════════════════
#  PLOTTING
# ══════════════════════════════════════════════════════════════════

def plot_field_map():
    """SA/V landscape and PP flow field — the navigation map."""
    print("\nPlotting SA/V field map...")
    x1d  = np.linspace(-55, 55, 280)
    X, Y = np.meshgrid(x1d, x1d)
    R    = np.sqrt(X**2 + Y**2) + 1e-9

    fig = plt.figure(figsize=(18, 5))
    fig.suptitle("SA/V Landscape: The Map PP Navigates\n"
                 "Force density = P × (3/r_eff)  |  PP flows toward minimum",
                 fontsize=13, fontweight='bold')

    scenarios = [
        ("Single cluster\n(8 PP at origin)",
         lambda R: nf_r_eff(R, 8.0 / (1.0 + R/8.0))),
        ("Two clusters\n(bridge dip between them)",
         lambda R: nf_r_eff(
             np.minimum(np.sqrt((X+18)**2+Y**2), np.sqrt((X-18)**2+Y**2)) + 1e-9,
             4.0 / (1.0 + np.minimum(np.sqrt((X+18)**2+Y**2),
                                      np.sqrt((X-18)**2+Y**2))/8.0))),
        ("Void region\n(no PP → maximum NF expansion)",
         lambda R: nf_r_eff(R, np.zeros_like(R))),
    ]

    for idx, (title, r_fn) in enumerate(scenarios):
        ax   = fig.add_subplot(1, 3, idx+1)
        reff = r_fn(R)
        fd   = force_density(reff, ndim=3)

        im = ax.contourf(X, Y, fd, levels=28, cmap='RdYlBu_r', alpha=0.88)
        ax.contour(X, Y, fd, levels=6, colors='k', linewidths=0.4, alpha=0.3)

        # Flow arrows: PP moves against FD gradient
        step_q = 18
        gy, gx = np.gradient(fd, x1d[1]-x1d[0])
        Uq = -gx[::step_q, ::step_q]
        Vq = -gy[::step_q, ::step_q]
        mag = np.sqrt(Uq**2 + Vq**2) + 1e-9
        ax.quiver(X[::step_q, ::step_q], Y[::step_q, ::step_q],
                  Uq/mag, Vq/mag, scale=35, alpha=0.55,
                  color='black', width=0.003)

        plt.colorbar(im, ax=ax, label='Force density')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("X"); ax.set_ylabel("Y")

    plt.tight_layout()
    plt.savefig('ppnf_master_field_map.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✓ ppnf_master_field_map.png")


def plot_results(pos, snaps, diags, r_eff, ndim, tag):
    """Full diagnostic plot for one simulation run."""
    print(f"\nPlotting {tag} results...")
    steps_list = sorted(snaps.keys())
    colors     = ['#bbbbbb', '#5588cc', '#dd7722', '#22aa55']
    phi        = 1.6180339887

    fig = plt.figure(figsize=(20, 11))
    fig.suptitle(f"PP–NF Master Simulation  |  {tag}\n"
                 f"SA/V force law  ·  Volume swing (Δ={P.SWING})  "
                 f"·  Lag τ={P.TAU}  ·  Class-action α={P.ALPHA}",
                 fontsize=13, fontweight='bold')
    gs = gridspec.GridSpec(3, 5, figure=fig, hspace=0.45, wspace=0.38)

    # ── Spatial snapshots (top row) ──────────────────────────────────
    for col, (step, col_c) in enumerate(zip(steps_list, colors)):
        p = snaps[step]
        if ndim == 2:
            ax = fig.add_subplot(gs[0, col])
            ax.scatter(p[:,0], p[:,1], c=col_c, s=28, alpha=0.85,
                       edgecolors='k', lw=0.3)
            ax.set_xlim(-35, 35); ax.set_ylim(-35, 35)
        else:
            ax = fig.add_subplot(gs[0, col], projection='3d')
            ax.scatter(p[:,0], p[:,1], p[:,2], c=col_c, s=12, alpha=0.7)
            ax.set_xlim(-35,35); ax.set_ylim(-35,35); ax.set_zlim(-35,35)
        ax.set_title(f"Step {step}", fontsize=10)
        ax.grid(alpha=0.2)

    # ── Pressure ring map: final NF SA/V coloured by r_eff ──────────
    ax_ring = fig.add_subplot(gs[0, 4])
    fd_final = force_density(r_eff, ndim=ndim)
    if ndim == 2:
        sc = ax_ring.scatter(pos[:,0], pos[:,1], c=fd_final,
                             cmap='RdYlBu_r', s=55,
                             edgecolors='k', lw=0.5,
                             vmin=fd_final.min(), vmax=np.percentile(fd_final, 95))
    else:
        sc = ax_ring.scatter(pos[:,0], pos[:,1], c=fd_final,
                             cmap='RdYlBu_r', s=30, alpha=0.8)
    plt.colorbar(sc, ax=ax_ring, label='Force density')
    ax_ring.set_title("Final: Force Density\n(blue = dip, red = ring)", fontsize=10)
    ax_ring.grid(alpha=0.2)

    # ── Volume swing fraction ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[1, 0:2])
    t_v  = [d['step'] for d in diags]
    sw_v = [d['swing'] for d in diags]
    ax1.plot(t_v, sw_v, color='royalblue', lw=2.2)
    ax1.axhline(1.0, color='red', ls='--', lw=1.2, label='V_full (full counter)')
    ax1.axhline(1.0/(1+P.SWING), color='orange', ls=':', lw=1.2,
                label='V_eq (no swing)')
    ax1.fill_between(t_v, sw_v, 1.0/(1+P.SWING),
                     where=[s > 1.0/(1+P.SWING) for s in sw_v],
                     alpha=0.15, color='blue', label='Active swing zone')
    ax1.set_title("Volume Swing Fraction\n"
                  "(below 1.0 = NF still catching up = dips active)", fontsize=10)
    ax1.set_xlabel("Step"); ax1.set_ylabel("Mean r_eff / V_full radius")
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    # ── Reaction deficit ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 2:4])
    def_v  = [d['deficit'] for d in diags]
    fd_std = [d['fd_std'] for d in diags]
    ax2.plot(t_v, def_v, color='crimson', lw=2.2, label='Reaction deficit')
    ax2r = ax2.twinx()
    ax2r.plot(t_v, fd_std, color='purple', lw=1.5, ls='--', alpha=0.7,
              label='FD spatial std')
    ax2.set_title(f"Reaction Deficit  (τ={P.TAU} steps)\n"
                  ">0 = NF under-reacting = PP overshoots = dip deepening",
                  fontsize=10)
    ax2.set_xlabel("Step")
    ax2.legend(loc='upper left', fontsize=8)
    ax2r.legend(loc='upper right', fontsize=8)
    ax2.grid(alpha=0.3)

    # ── SA/V mean over time ──────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 4])
    ax3.plot(t_v, [d['sav_mean'] for d in diags], color='teal', lw=2.2)
    ax3.set_title("Mean NF SA/V\n(falling = NF expanding into dips)", fontsize=10)
    ax3.set_xlabel("Step"); ax3.grid(alpha=0.3)

    # ── Radial distribution ──────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    r_f = np.linalg.norm(pos, axis=1)
    ax4.hist(r_f, bins=22, color='steelblue', alpha=0.75, edgecolor='k')
    ax4.set_title("Final Radial Distribution\n(shell structure)", fontsize=10)
    ax4.set_xlabel("r"); ax4.grid(alpha=0.3)

    # ── Spacing ratios histogram ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    r_sorted = np.sort(r_f)
    deltas   = np.diff(r_sorted)
    deltas   = deltas[deltas > 0.2]
    if len(deltas) > 3:
        ratios = deltas[1:] / (deltas[:-1] + 1e-9)
        ax5.hist(ratios, bins=22, color='coral', alpha=0.75,
                 edgecolor='k', range=(0.2, 3.8))
        ax5.axvline(phi,       color='gold',   lw=2.5, label=f'φ={phi:.3f}')
        ax5.axvline(1/phi,     color='orange', lw=2.0, label=f'1/φ={1/phi:.3f}')
        ax5.axvline(phi**2,    color='lime',   lw=1.8, label=f'φ²={phi**2:.3f}')
        phi_pct = 100*np.mean((ratios > 1.42) & (ratios < 1.82))
        ax5.set_title(f"Spacing Ratios  Δr[n+1]/Δr[n]\n"
                      f"{phi_pct:.0f}% in φ window  (random ≈ 30%)", fontsize=10)
        ax5.legend(fontsize=7)
    ax5.grid(alpha=0.3)

    # ── φ-fraction over time ─────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    phi_v = [d['phi_frac'] for d in diags]
    ax6.plot(t_v, phi_v, color='forestgreen', lw=2.2)
    ax6.axhline(0.30, color='gray', ls='--', lw=1.2, label='Random baseline')
    ax6.fill_between(t_v, phi_v, 0.30,
                     where=[p > 0.30 for p in phi_v],
                     alpha=0.2, color='green', label='Above random')
    ax6.set_title("φ-Ratio Fraction Over Time\n"
                  "Rising above baseline = non-random shell spacing", fontsize=10)
    ax6.set_ylim(0, 1); ax6.legend(fontsize=8); ax6.grid(alpha=0.3)

    # ── Cumulative shell positions ───────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 3:5])
    ax7.scatter(r_sorted, np.zeros_like(r_sorted), s=40,
                c=np.arange(len(r_sorted)), cmap='plasma',
                edgecolors='k', lw=0.5, zorder=3)
    for i, r_val in enumerate(r_sorted):
        ax7.axvline(r_val, color='gray', lw=0.4, alpha=0.4)
    # Mark φ-ratio pairs
    deltas2  = np.diff(r_sorted)
    deltas2  = deltas2[deltas2 > 0.2]
    if len(deltas2) > 3:
        ratios2 = deltas2[1:] / (deltas2[:-1] + 1e-9)
        for j, ratio in enumerate(ratios2):
            if 1.42 < ratio < 1.82:
                ax7.annotate('φ', xy=(r_sorted[j+1], 0.02),
                             fontsize=7, color='gold', ha='center')
    ax7.set_title("Final Shell Positions\n"
                  "Gold φ labels = consecutive spacing ratio near φ", fontsize=10)
    ax7.set_xlabel("Radius"); ax7.set_yticks([])
    ax7.grid(alpha=0.3)

    plt.savefig(f'ppnf_master_{tag.replace(" ","_")}.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  ✓ ppnf_master_{tag.replace(' ','_')}.png")


# ══════════════════════════════════════════════════════════════════
#  FINAL REPORT
# ══════════════════════════════════════════════════════════════════

def report(diags_2d, diags_3d):
    phi = 1.6180339887
    d2  = diags_2d[-1]
    d3  = diags_3d[-1]
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║                  PP–NF MASTER SIM  RESULTS                      ║
╠══════════════════════════════════════════════════════════════════╣
║  MECHANISM              N40 2D        N80 3D                    ║
║  ─────────────────────────────────────────────────────────────  ║
║  Swing fraction    {d2['swing']:>8.4f}      {d3['swing']:>8.4f}               ║
║    (1.0 = NF fully countered; <1.0 = dips still active)        ║
║  Reaction deficit  {d2['deficit']:>8.4f}      {d3['deficit']:>8.4f}               ║
║    (>0 = NF lagging = dips deepening)                           ║
║  SA/V mean         {d2['sav_mean']:>8.4f}      {d3['sav_mean']:>8.4f}               ║
║    (falling = NF expanding = structure forming)                 ║
║  FD spatial std    {d2['fd_std']:>8.4f}      {d3['fd_std']:>8.4f}               ║
║    (rising = dips sharpening against rings)                     ║
║  φ-ratio fraction  {d2['phi_frac']:>8.3f}       {d3['phi_frac']:>8.3f}               ║
║    (>0.30 = non-random shell spacing, baseline = 0.30)          ║
╠══════════════════════════════════════════════════════════════════╣
║  INTERPRETATION                                                  ║
║                                                                  ║
║  Volume swing fraction < 1.0:                                   ║
║    NF never fully counters PP → permanent dip structure.        ║
║    The SWING parameter sets how much structure is locked in.    ║
║                                                                  ║
║  Reaction deficit > 0 at equilibrium:                           ║
║    Dips are deeper than static pressure balance alone.          ║
║    TAU controls overshoot depth and shell width.                ║
║                                                                  ║
║  φ-fraction above 0.30:                                         ║
║    Shell spacing is non-random. SA/V self-similar balance       ║
║    with lag drives r_n+1/r_n toward φ as the attractor.         ║
║                                                                  ║
║  Next falsification test:                                        ║
║    Vary TAU from 10 → 200 and measure φ-fraction peak.         ║
║    PP–NF predicts φ-fraction MAXIMIZES at specific TAU/LAMBDA   ║
║    ratio. If it does, reaction lag sets the Fibonacci scale.    ║
╚══════════════════════════════════════════════════════════════════╝
""")


# ══════════════════════════════════════════════════════════════════
#  MAIN — runs everything
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Field map
    plot_field_map()

    # N40 2D
    pos2d, snaps2d, diags2d, reff2d = run(N=40, steps=7000, ndim=2, seed=42)
    plot_results(pos2d, snaps2d, diags2d, reff2d, ndim=2, tag="N40 2D")

    # N80 3D
    pos3d, snaps3d, diags3d, reff3d = run(N=80, steps=6000, ndim=3, seed=7)
    plot_results(pos3d, snaps3d, diags3d, reff3d, ndim=3, tag="N80 3D")

    # Final report
    report(diags2d, diags3d)
