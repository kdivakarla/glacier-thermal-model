"""Panel user interface for the glacier thermal model.

Launch:  panel serve app.py --show

UI code only: all physics and numerics live in the glacier_thermal package.
"""
import numpy as np
import pandas as pd
import panel as pn
from matplotlib.figure import Figure

from glacier_thermal import (DEFAULT_MATERIALS, SECONDS_PER_DAY, SECONDS_PER_YEAR, Layer,
                             SurfaceForcing, build_grid, explicit_dt_limit, pressure_melting_point,
                             cell_peclet_number, peclet_number, run_simulation, steady_state,
                             velocity_profile)

pn.extension("tabulator", sizing_mode="stretch_width")

DAY, YEAR = SECONDS_PER_DAY, SECONDS_PER_YEAR
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
LAYER_SHADES = {"snow": "#e8eef7", "firn": "#d5e2f2", "ice": "#bcd3ee",
                "debris": "#d9cbb8", "rock": "#c9c4bd"}

# ----------------------------------------------------------------------------- inputs
def _row(material, thickness):
    p = DEFAULT_MATERIALS[material]
    return dict(name=material, kind=p["kind"], thickness_m=thickness,
                rho_kg_m3=p["rho"], k_W_mK=p["k"], c_J_kgK=p["c"])

layer_table = pn.widgets.Tabulator(
    pd.DataFrame([_row("snow", 1.0), _row("firn", 14.0), _row("ice", 135.0)]),
    show_index=False, selectable="checkbox", height=190, layout="fit_data_stretch",
    editors={"kind": {"type": "list", "values": ["snow", "firn", "ice", "debris", "rock"]}},
    titles={"thickness_m": "thickness (m)", "rho_kg_m3": "ρ (kg/m³)", "k_W_mK": "k (W/m/K)",
            "c_J_kgK": "c (J/kg/K)"},
)
material_select = pn.widgets.Select(name="Add material", options=list(DEFAULT_MATERIALS), value="ice")
add_btn = pn.widgets.Button(name="Add layer", button_type="default")
remove_btn = pn.widgets.Button(name="Remove selected", button_type="default")

T_mean = pn.widgets.FloatInput(name="Mean air temperature (°C)", value=-8.0, step=0.5)
amplitude = pn.widgets.FloatInput(name="Seasonal amplitude (°C)", value=12.0, step=0.5, start=0)
trend = pn.widgets.FloatInput(name="Warming trend (°C/yr)", value=0.0, step=0.01)
step_size = pn.widgets.FloatInput(name="Step change (°C)", value=0.0, step=0.5)
step_year = pn.widgets.FloatInput(name="Step time (yr)", value=0.0, step=1.0, start=0)

# Toggle buttons: the selected option is solid dark blue with bold white text; others are outlined.
TOGGLE_CSS = """
:host .bk-btn-group .bk-btn {
  background: #ffffff !important; color: #1f4e8c !important; border: 1.5px solid #1f4e8c !important;
}
:host .bk-btn-group .bk-btn.bk-active {
  background: #163d70 !important; color: #ffffff !important; font-weight: 700 !important;
  box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.45) !important;
}
"""
toggle_style = dict(button_type="primary", button_style="outline", stylesheets=[TOGGLE_CSS])
bottom_bc = pn.widgets.RadioButtonGroup(name="Bottom BC", options=["Geothermal flux", "Fixed temperature"],
                                        **toggle_style)
accum_input = pn.widgets.FloatInput(name="Accumulation / ice flow (m ice/yr, 0 = off)", value=0.0,
                                    step=0.05, start=0.0)
advection = pn.widgets.RadioButtonGroup(name="Advection differencing", options=["central", "upwind"],
                                        value="central", **toggle_style)
flow_info = pn.pane.Markdown("", margin=(0, 10))
G_input = pn.widgets.FloatInput(name="Geothermal flux G (W/m²)", value=0.06, step=0.01, start=0)
T_bottom = pn.widgets.FloatInput(name="Bottom temperature (°C)", value=-2.0, step=0.5)

dz_input = pn.widgets.FloatInput(name="Δz (m)", value=0.5, step=0.1, start=0.01)
dt_input = pn.widgets.FloatInput(name="Δt (days)", value=1.0, step=0.5, start=0.001)
years_input = pn.widgets.FloatInput(name="Run length (yr)", value=30.0, step=5, start=0.01)
scheme = pn.widgets.RadioButtonGroup(name="Scheme", options=["CN", "FTCS"], value="CN", **toggle_style)
initial = pn.widgets.Select(name="Initial condition", value="steady",
                            options={"Steady state for mean air T and G": "steady",
                                     "Uniform at mean air T": "uniform",
                                     "Linear: surface → chosen bottom temperature": "linear"})
T_init_bottom = pn.widgets.FloatInput(name="Initial bottom temperature (°C)", value=-5.0, step=0.5,
                                      visible=False)
melt_cap = pn.widgets.Checkbox(name="Melting cap: ice stays ≤ T_pmp, extra heat melts ice", value=True)
steady_info = pn.pane.Markdown("", margin=(0, 10))
stability = pn.pane.Markdown("", margin=(0, 10))
run_btn = pn.widgets.Button(name="Run simulation", button_type="primary")
status = pn.pane.Markdown("Press **Run simulation**.", margin=(0, 10))
time_slider = pn.widgets.DiscreteSlider(name="Profile time (yr)", options=[0.0], value=0.0)
player = pn.widgets.Player(name="Animate profile (▶ play, ⏸ pause)", start=0, end=1, value=0,
                           interval=60, loop_policy="loop", show_value=False, show_loop_controls=False,
                           visible_buttons=["slower", "play", "pause", "faster", "first", "last"],
                           scale_buttons=1.3, disabled=True)

# ----------------------------------------------------------------------------- helpers
def current_layers():
    df = layer_table.value
    return [Layer(name=str(r.name), thickness=float(r.thickness_m), rho=float(r.rho_kg_m3),
                  k=float(r.k_W_mK), c=float(r.c_J_kgK), kind=str(r.kind))
            for r in df.itertuples()]


def update_stability(*_):
    try:
        bottom = "flux" if bottom_bc.value == "Geothermal flux" else "temperature"
        grid = build_grid(current_layers(), dz_input.value)
        w = velocity_profile(grid, accum_input.value / YEAR)
        limit = explicit_dt_limit(grid, bottom, w, advection.value) / DAY
    except Exception as err:  # invalid table entry
        stability.object = f"⚠️ {err}"
        return
    msg = f"FTCS stability limit: Δt ≤ **{limit:.3g} days** (α = κΔt/Δz² ≤ ½)."
    if scheme.value == "FTCS" and dt_input.value > limit:
        msg += "  \n⚠️ **Δt exceeds the limit: FTCS will become unstable.**"
    elif scheme.value == "CN":
        msg += "  \nCN is unconditionally stable."
    stability.object = msg
    update_flow_info(grid, w)


def update_flow_info(grid, w):
    """Peclet numbers for the ice-flow term."""
    a = accum_input.value / YEAR
    advection.visible = a > 0
    if a <= 0:
        flow_info.object = "No ice flow: pure conduction."
        return
    pe, pe_cell = peclet_number(grid, a), cell_peclet_number(grid, w)
    regime = ("conduction dominates" if pe < 1 else "flow and conduction comparable" if pe < 3
              else "flow dominates: cold ice carried toward the bed")
    msg = f"Péclet number Pe = aH/κ = **{pe:.2g}** ({regime}). Grid Péclet w·Δz/κ = {pe_cell:.2g}"
    if advection.value == "central" and pe_cell > 2:
        msg += "  \n⚠️ Grid Péclet > 2: central differences may wiggle; use upwind or a smaller Δz."
    else:
        msg += " (central differences are safe below 2)."
    flow_info.object = msg


def add_layer(_):
    df = pd.concat([layer_table.value, pd.DataFrame([_row(material_select.value, 10.0)])],
                   ignore_index=True)
    layer_table.value = df


def remove_layers(_):
    if layer_table.selection and len(layer_table.value) > len(layer_table.selection):
        layer_table.value = layer_table.value.drop(index=layer_table.selection).reset_index(drop=True)
        layer_table.selection = []


def update_steady_info(*_):
    """Show where the column is heading: the steady-state bed temperature for these inputs."""
    if bottom_bc.value != "Geothermal flux":
        steady_info.object = ""
        return
    try:
        layers = current_layers()
        grid = build_grid(layers, dz_input.value)
        T_ss = steady_state(grid, T_mean.value, "flux", G_input.value,
                            w=velocity_profile(grid, accum_input.value / YEAR),
                            advection=advection.value)
    except Exception:
        steady_info.object = ""
        return
    T_bed = float(np.interp(grid.z_bed, grid.z, T_ss))
    T_pmp = float(pressure_melting_point(layers, grid.z_bed)[0])
    verdict = "above T_pmp → bed would melt" if T_bed >= T_pmp else "below T_pmp → frozen bed"
    steady_info.object = (f"Steady-state bed temperature for these settings: **{T_bed:.2f} °C** "
                          f"(T_pmp = {T_pmp:.2f} °C, {verdict}).")


def update_visibility(*_):
    flux = bottom_bc.value == "Geothermal flux"
    G_input.visible = flux
    T_bottom.visible = not flux
    T_init_bottom.visible = initial.value == "linear"


add_btn.on_click(add_layer)
remove_btn.on_click(remove_layers)
for w in (dz_input, dt_input, scheme, bottom_bc, accum_input, advection):
    w.param.watch(update_stability, "value")
layer_table.param.watch(update_stability, "value")
for w in (layer_table, dz_input, bottom_bc, G_input, T_mean, accum_input, advection):
    w.param.watch(update_steady_info, "value")
for w in (bottom_bc, initial):
    w.param.watch(update_visibility, "value")
update_stability()
update_steady_info()
update_visibility()

# ----------------------------------------------------------------------------- plots
profile_pane = pn.pane.Matplotlib(height=480, tight=True, format="svg")
heatmap_pane = pn.pane.Matplotlib(height=480, tight=True)
trumpet_pane = pn.pane.Matplotlib(height=420, tight=True, format="svg")
bed_pane = pn.pane.Matplotlib(height=420, tight=True, format="svg")
state = {"result": None}


def _shade_layers(ax, result):
    g = result.grid
    for L, top, bot in zip(g.layers, g.interfaces[:-1], g.interfaces[1:]):
        ax.axhspan(top, bot, color=LAYER_SHADES[L.kind], alpha=0.6, lw=0)
        ax.text(0.99, (top + bot) / 2, L.name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8, color=GRAY)


def profile_xlim(result):
    """One fixed temperature axis for the whole run (all saved profiles and T_pmp)."""
    T = result.T
    sane = np.all(np.abs(T) < 1e3, axis=1)        # ignore frames after an FTCS blow-up
    T = T[sane] if sane.any() else np.clip(T, -1e3, 1e3)
    lo = min(T.min(), result.T_pmp.min())
    hi = max(T.max(), result.T_pmp.max())
    pad = 0.05 * (hi - lo) + 0.5
    return lo - pad, hi + pad


def plot_profile(result, i):
    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    _shade_layers(ax, result)
    ax.plot(result.T[i], result.z, color=BLUE, lw=2, label=f"T at t = {result.t[i]/YEAR:.2f} yr")
    ax.plot(result.T_pmp, result.z, "--", color=ORANGE, lw=1.5, label="pressure-melting point")
    hot = result.is_ice & (result.T[i] >= result.T_pmp - 1e-9)
    if hot.any():
        label = "at T_pmp (melting)" if result.meta.get("melt_cap") else "at/above T_pmp"
        ax.plot(result.T[i][hot], result.z[hot], "o", color=ORANGE, ms=4, label=label)
    ax.axhline(result.z_bed, color=GRAY, lw=1)
    ax.set(xlabel="temperature (°C)", ylabel="depth (m)", ylim=(result.z[-1], 0),
           xlim=profile_xlim(result), title="Temperature profile")
    ax.legend(loc="lower left", fontsize=8)
    return fig


def plot_heatmap(result):
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()
    m = ax.pcolormesh(result.t / YEAR, result.z, result.T.T, cmap="RdYlBu_r", shading="auto")
    fig.colorbar(m, ax=ax, label="temperature (°C)")
    ax.set(xlabel="time (yr)", ylabel="depth (m)", ylim=(result.z[-1], 0), title="Depth–time temperature")
    return fig


def plot_trumpet(result):
    fig = Figure(figsize=(6, 5.5))
    ax = fig.subplots()
    _shade_layers(ax, result)
    ax.fill_betweenx(result.z, result.envelope_min, result.envelope_max, color=BLUE, alpha=0.25, lw=0)
    ax.plot(result.envelope_min, result.z, color=BLUE, lw=1.5, label="min over final year")
    ax.plot(result.envelope_max, result.z, color=ORANGE, lw=1.5, label="max over final year")
    ax.set(xlabel="temperature (°C)", ylabel="depth (m)", ylim=(result.z[-1], 0),
           title="Annual envelope (trumpet curve)")
    ax.legend(loc="lower left", fontsize=8)
    return fig


def plot_bed(result):
    fig = Figure(figsize=(7, 5.5))
    show_melt = bool(result.meta.get("melt_cap")) and result.melt_basal[-1] > 0
    if show_melt:   # two panels sharing the time axis (never two y-scales on one plot)
        ax, ax_melt = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    else:
        ax = fig.subplots()
    ax.plot(result.t_all / YEAR, result.T_bed, color=BLUE, lw=1.5, label=f"T at bed ({result.z_bed:.1f} m)")
    ax.axhline(result.T_pmp_bed, color=ORANGE, ls="--", lw=1.5, label="T_pmp at bed")
    if np.isfinite(result.t_bed_reaches_pmp):
        ax.axvline(result.t_bed_reaches_pmp / YEAR, color=GRAY, lw=1)
    ax.set(ylabel="temperature (°C)", title="Bed temperature" + (" and basal melt" if show_melt else ""))
    finite = result.T_bed[np.isfinite(result.T_bed) & (np.abs(result.T_bed) < 1e3)]
    if finite.size:   # at least a 2 °C window, so a bed held at T_pmp reads as flat
        lo, hi = min(finite.min(), result.T_pmp_bed), max(finite.max(), result.T_pmp_bed)
        if hi - lo < 2.0:
            mid = 0.5 * (lo + hi)
            ax.set_ylim(mid - 1.0, mid + 1.0)
    ax.legend(fontsize=8)
    if show_melt:
        ax_melt.plot(result.t_all / YEAR, result.melt_basal * 1000, color=ORANGE, lw=1.5)
        ax_melt.set(xlabel="time (yr)", ylabel="cumulative basal\nmelt (mm w.e.)")
        ax_melt.set_ylim(bottom=0)
    else:
        ax.set_xlabel("time (yr)")
    fig.tight_layout()
    return fig


def show_profile(event=None):
    r = state["result"]
    if r is not None:
        i = int(np.argmin(np.abs(r.t / YEAR - time_slider.value)))
        profile_pane.object = plot_profile(r, i)


time_slider.param.watch(show_profile, "value")


def player_to_slider(event):
    """Animation: each player tick selects the next saved time on the slider."""
    if time_slider.options:
        time_slider.value = time_slider.options[min(event.new, len(time_slider.options) - 1)]


def slider_to_player(event):
    """Keep the player's position in step when the slider is dragged by hand."""
    i = time_slider.options.index(event.new) if event.new in time_slider.options else 0
    if player.value != i:
        player.value = i


player.param.watch(player_to_slider, "value")
time_slider.param.watch(slider_to_player, "value")

def _melt_summary(r):
    """Melt totals for the status line (mm of water equivalent)."""
    last = r.t_all >= r.t_all[-1] - YEAR
    j = int(np.argmax(last))
    span = (r.t_all[-1] - r.t_all[j]) / YEAR
    rate = (r.melt_basal[-1] - r.melt_basal[j]) * 1000 / span if span > 0 else 0.0
    text = (f"💧 Melting cap on: the bed is held at T_pmp. Basal melt: **{r.melt_basal[-1]*1000:.1f} mm "
            f"w.e.** in total, **{rate:.2f} mm w.e./yr** over the final year.")
    other = (r.melt_total[-1] - r.melt_basal[-1]) * 1000
    if other > 0.05:
        text += f" Melt elsewhere in the column: {other:.1f} mm w.e."
    return text


# ----------------------------------------------------------------------------- run
def run(_):
    run_btn.loading = True
    status.object = "Running…"
    try:
        forcing = SurfaceForcing(T_mean=T_mean.value, amplitude=amplitude.value, trend=trend.value,
                                 step=step_size.value, step_time=step_year.value * YEAR)
        flux = bottom_bc.value == "Geothermal flux"
        r = run_simulation(current_layers(), forcing, G=G_input.value if flux else 0.0,
                           dz=dz_input.value, dt=dt_input.value * DAY,
                           t_end=years_input.value * YEAR, scheme=scheme.value,
                           initial=initial.value, T_init=T_init_bottom.value, bottom="flux" if flux else "temperature",
                           T_bottom=None if flux else T_bottom.value,
                           linear_solver="banded", n_save=400, melt_cap=melt_cap.value,
                           accumulation=accum_input.value / YEAR, advection=advection.value)
    except Exception as err:
        status.object = f"⚠️ {err}"
        run_btn.loading = False
        return
    state["result"] = r
    heatmap_pane.object = plot_heatmap(r)
    trumpet_pane.object = plot_trumpet(r)
    bed_pane.object = plot_bed(r)
    times = [round(float(t) / YEAR, 3) for t in r.t]
    time_slider.options = times
    time_slider.value = times[-1]
    player.end = len(times) - 1
    player.step = max(1, len(times) // 150)        # ~150 frames per animation at most
    player.value = len(times) - 1
    player.disabled = False
    show_profile()

    m = r.meta
    lines = [f"**Done.** N = {m['N']} nodes, Δz = {m['dz']:.3g} m, Δt = {m['dt']/DAY:.3g} days, "
             f"{m['n_steps']} steps, scheme {m['scheme']}."
             + (f" Ice flow: a = {accum_input.value:g} m/yr, Pe = {m['peclet']:.2g} ({m['advection']})."
                if m["accumulation"] > 0 else "")]
    if m["blew_up"]:
        lines.append(f"⚠️ **FTCS became unstable** at t = {r.t[-1]/YEAR:.2f} yr (|T| > 10⁶ °C).")
    if m["blew_up"]:
        pass   # results after the blow-up are meaningless
    elif np.isfinite(r.t_bed_reaches_pmp):
        when = ("from the start" if r.t_bed_reaches_pmp == 0
                else f"at t = {r.t_bed_reaches_pmp/YEAR:.2f} yr")
        lines.append(f"🔥 Bed reaches the pressure-melting point ({r.T_pmp_bed:.2f} °C) {when} "
                     f"→ **temperate (wet) bed**.")
        if m["melt_cap"]:
            lines.append(_melt_summary(r))
        else:
            lines.append("Note: the melting cap is off, so ice temperatures shown above T_pmp are not "
                         "physical. Turn the cap on to hold the bed at T_pmp and compute melt.")
    else:
        if m["melt_cap"] and r.melt_total[-1] > 5e-5:
            lines.append(f"💧 Melt inside the column (above the bed): "
                         f"{r.melt_total[-1]*1000:.1f} mm w.e.")
        lines.append(f"❄️ Bed stays below T_pmp ({r.T_pmp_bed:.2f} °C): **frozen (cold) bed**. "
                     f"Final bed T = {r.T_bed[-1]:.2f} °C.")
    status.object = "  \n".join(lines)
    run_btn.loading = False


run_btn.on_click(run)

# ----------------------------------------------------------------------------- layout
sidebar = [
    pn.pane.Markdown("### Layers (surface first)"), layer_table,
    pn.Row(material_select, add_btn, remove_btn),
    pn.pane.Markdown("### Surface forcing"), pn.Row(T_mean, amplitude), pn.Row(trend, step_size, step_year),
    pn.pane.Markdown("### Bottom boundary"), bottom_bc, pn.Row(G_input, T_bottom), melt_cap, steady_info,
    pn.pane.Markdown("### Ice flow (advection)"), accum_input, advection, flow_info,
    pn.pane.Markdown("### Numerics"), pn.Row(dz_input, dt_input, years_input), scheme, initial, T_init_bottom, stability,
    run_btn,
]
main = [
    status,
    pn.Row(pn.Column(time_slider, player, profile_pane), heatmap_pane),
    pn.Row(trumpet_pane, bed_pane),
]
pn.template.FastListTemplate(
    title="Glacier Thermal Model — 1D layered heat conduction",
    sidebar=sidebar, main=main, sidebar_width=460,
).servable()
