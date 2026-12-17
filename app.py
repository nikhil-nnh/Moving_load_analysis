# ================================================================
# MOVING TRAIN LOAD ON BEAMS — GRADIO WEB DASHBOARD
# Beam systems: Simply Supported (1 span) OR Two-Span Continuous
# Train: WAG-9 Twin / WAG-12B + BOXN / BOBO (BOBRN proxy)
# Outputs: selected-section BM and SF, SFD/BMD, crossing envelopes,
# influence lines, support reactions, axle locations, Excel export.
# Run in Google Colab or Python. In Colab, a temporary share URL opens.
# ================================================================

import os
import tempfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import gradio as gr
from plotly.subplots import make_subplots

G = 9.80665  # kN per tonne-force

# ---------------- VEHICLE DATA / EDITABLE REPRESENTATIVE PRESETS ----------------
WAGONS = {
    "BOXN": dict(bc=6.524, wb=2.000, pitch=10.713, body=9.784, axle=20.32),
    "BOBO / BOBRN hopper proxy": dict(bc=6.790, wb=2.000, pitch=10.600, body=9.671, axle=20.32)
}
LOAD_CASES = [
    "RDSO nominal BOXN / BOBRN: 20.32 t/axle",
    "BOXNHL drawing reference from uploaded slide: 22.9 t/axle",
    "DFC design load from uploaded slide: 32.5 t/axle",
    "Custom axle load"
]

# ---------------- TRAIN COMPOSITION ----------------
def build_train(engine, wagon, nw, load_case, custom_t, daf, loco_t, bc, wb, pitch, body):
    axles, segments = [], []

    def add(offset, unit, axle, tonnes, kind):
        axles.append(dict(offset=float(offset), unit=unit, axle=int(axle), tonnes=float(tonnes),
                          force=float(tonnes)*G*float(daf), kind=kind))

    if engine == "WAG-9 Twin":
        # Two Co-Co WAG-9 locomotives: 1.85 m within-bogie, 12 m bogie centres,
        # 15.7 m total wheelbase; 20.562 m over buffers (idealised geometry).
        pattern = [0, 1.85, 3.70, 12.00, 13.85, 15.70]
        length, overhang = 20.562, (20.562-15.70)/2
        for n, base in [(1, 0.0), (2, 20.562)]:
            for j, a in enumerate(pattern, 1):
                add(base+a, f"WAG-9 #{n}", j, loco_t, "Loco")
            segments.append(dict(left=-base-(length-overhang), right=-base+overhang,
                                 label=f"WAG-9 #{n}", kind="loco"))
        rear_face = -(2*length-overhang)
    elif engine == "WAG-12B":
        # 8 axles, two 19.2 m sections. Idealised symmetric section pattern:
        # 2.6 m bogie wheelbase, 10.2 m bogie-centre spacing per section.
        length, section, bogie_centres, bogie_wb = 38.4, 19.2, 10.2, 2.6
        first_c = (section-bogie_centres)/2
        first = [first_c-bogie_wb/2, first_c+bogie_wb/2,
                 first_c+bogie_centres-bogie_wb/2,
                 first_c+bogie_centres+bogie_wb/2]
        pattern = first + [v+section for v in first]
        overhang = first[0]
        for j, a in enumerate(pattern, 1):
            add(a-overhang, "WAG-12B", j, loco_t, "Loco")
        segments.append(dict(left=-(length-overhang), right=overhang,
                             label="WAG-12B", kind="loco"))
        rear_face = -(length-overhang)
    else:
        raise ValueError("Unsupported locomotive selection.")

    if int(nw) < 1 or bc <= wb or pitch < body:
        raise ValueError("Check wagon count and geometry: bogie centres > wheelbase and coupler pitch ≥ body length.")

    if load_case.startswith("RDSO nominal"):
        wagon_t = 20.32
    elif load_case.startswith("BOXNHL drawing"):
        wagon_t = 22.9
    elif load_case.startswith("DFC design"):
        wagon_t = 32.5
    else:
        wagon_t = float(custom_t)

    # Four axle positions: two axles per bogie.
    d, h = float(bc)/2, float(wb)/2
    local = [-d-h, -d+h, d-h, d+h]
    front_face = rear_face
    for i in range(1, int(nw)+1):
        centre = front_face - float(pitch)/2
        segments.append(dict(left=centre-float(body)/2, right=centre+float(body)/2,
                             label=f"W{i}", kind="wagon"))
        for j, dx in enumerate(local, 1):
            xrel = centre + dx
            add(-xrel, f"{wagon.split('/')[0]} {i:02d}", j, wagon_t, "Wagon")
        front_face = centre-float(pitch)/2

    axles.sort(key=lambda a: a["offset"])
    mass = (sum(a["tonnes"] for a in axles))
    return dict(axles=axles, segments=segments, tail=max(a["offset"] for a in axles),
                wagon_t=wagon_t, mass=mass, engine=engine, wagon=wagon,
                nw=int(nw), daf=float(daf))

# ---------------- BEAM MODEL / FINITE ELEMENT ASSEMBLY ----------------
def element_stiffness(EI, le):
    return EI/le**3*np.array([
        [12, 6*le, -12, 6*le],
        [6*le, 4*le**2, -6*le, 2*le**2],
        [-12, -6*le, 12, -6*le],
        [6*le, 2*le**2, -6*le, 4*le**2]
    ], dtype=float)


def hermite_N(xi, le):
    return np.array([
        1-3*xi**2+2*xi**3,
        le*(xi-2*xi**2+xi**3),
        3*xi**2-2*xi**3,
        le*(-xi**2+xi**3)
    ], dtype=float)


def prepare_beam(beam_type, span_lengths, EI, elems_per_span):
    if beam_type == "Simply supported (1 span)":
        lengths = [float(span_lengths[0])]
    else:
        lengths = [float(v) for v in span_lengths]
    if any(v <= 0 for v in lengths):
        raise ValueError("All active span lengths must be positive.")
    nper = int(elems_per_span)
    if nper < 4:
        raise ValueError("Use at least 4 elements per active span.")

    node_x = [0.0]
    support_nodes = [0]
    start = 0.0
    for Ls in lengths:
        for j in range(1, nper+1):
            node_x.append(start + Ls*j/nper)
        start += Ls
        support_nodes.append(len(node_x)-1)
    node_x = np.asarray(node_x, dtype=float)
    nnode = len(node_x)
    ndof = 2*nnode
    K = np.zeros((ndof, ndof), dtype=float)
    element_dofs = []
    for e in range(nnode-1):
        le = node_x[e+1]-node_x[e]
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        K[np.ix_(dofs, dofs)] += element_stiffness(float(EI), le)
        element_dofs.append((dofs, le))

    support_dofs = 2*np.asarray(support_nodes, dtype=int)  # vertical translations fixed; rotations free
    all_dofs = np.arange(ndof)
    free_dofs = np.setdiff1d(all_dofs, support_dofs)
    Kff = K[np.ix_(free_dofs, free_dofs)]
    # The stiffness matrix is constant for all positions of the same train crossing.
    Kff_inv = np.linalg.inv(Kff)
    return dict(beam_type=beam_type, lengths=lengths, total=sum(lengths),
                node_x=node_x, support_nodes=np.asarray(support_nodes),
                support_x=node_x[np.asarray(support_nodes)], support_dofs=support_dofs,
                free_dofs=free_dofs, K=K, Kff_inv=Kff_inv,
                element_dofs=element_dofs, EI=float(EI), nper=nper)


def assemble_train_loads(model, axle_positions, axle_forces):
    """Consistent nodal loading for point axles located anywhere in elements."""
    F = np.zeros(model["K"].shape[0], dtype=float)
    total = model["total"]
    nodes = model["node_x"]
    for x, P in zip(axle_positions, axle_forces):
        if x < -1e-10 or x > total+1e-10:
            continue
        xx = min(max(float(x), 0.0), total)
        if xx >= total-1e-12:
            e = len(nodes)-2
            xi = 1.0
        else:
            e = int(np.searchsorted(nodes, xx, side="right")-1)
            e = max(0, min(e, len(nodes)-2))
            le = nodes[e+1]-nodes[e]
            xi = (xx-nodes[e])/le
        dofs, le = model["element_dofs"][e]
        F[dofs] -= float(P)*hermite_N(xi, le)  # downward P; v positive upward
    return F


def solve_train_position(model, train, lead_x):
    offsets = np.asarray([a["offset"] for a in train["axles"]], dtype=float)
    forces = np.asarray([a["force"] for a in train["axles"]], dtype=float)
    positions_all = float(lead_x)-offsets
    mask = (positions_all >= -1e-10) & (positions_all <= model["total"]+1e-10)
    positions = np.clip(positions_all[mask], 0.0, model["total"])
    P = forces[mask]
    F = assemble_train_loads(model, positions, P)
    d = np.zeros(model["K"].shape[0], dtype=float)
    d[model["free_dofs"]] = model["Kff_inv"] @ F[model["free_dofs"]]
    residual = model["K"] @ d - F
    support_reactions = residual[model["support_dofs"]]
    return dict(
        d=d, F=F, residual=residual,
        support_reactions=support_reactions,
        support_x=model["support_x"],
        axle_x=positions, axle_P=P,
        active_axles=int(mask.sum()), active_load=float(np.sum(P)),
        total_load=float(np.sum(P)),
        reaction_residual=float(np.sum(support_reactions)-np.sum(P))
    )


def section_response(state, section_x):
    x = float(section_x)
    sx = state["support_x"]
    sr = state["support_reactions"]
    ax = state["axle_x"]
    ap = state["axle_P"]
    M = float(np.sum(sr*np.maximum(0.0, x-sx)) -
              np.sum(ap*np.maximum(0.0, x-ax)))
    tol = 1e-9
    V_left = float(np.sum(sr[sx < x-tol]) - np.sum(ap[ax < x-tol]))
    V_right = float(np.sum(sr[sx <= x+tol]) - np.sum(ap[ax <= x+tol]))
    return dict(M=M, VL=V_left, VR=V_right, x=x)


def current_diagrams(model, state, n_points=1001):
    total = model["total"]
    x = np.linspace(0.0, total, int(n_points))
    sx, sr = state["support_x"], state["support_reactions"]
    ax, ap = state["axle_x"], state["axle_P"]
    M = np.zeros_like(x)
    for xs, R in zip(sx, sr):
        M += R*np.maximum(0.0, x-xs)
    for xa, P in zip(ax, ap):
        M -= P*np.maximum(0.0, x-xa)

    # Exact step shear from all support reactions and axle forces.
    jumps = {}
    for xs, R in zip(sx, sr):
        key = round(float(xs), 9)
        jumps[key] = jumps.get(key, 0.0) + float(R)
    for xa, P in zip(ax, ap):
        key = round(float(xa), 9)
        jumps[key] = jumps.get(key, 0.0) - float(P)
    events = sorted((xv, j) for xv, j in jumps.items())
    xv, vv = [0.0], [0.0]
    current_v = 0.0
    for loc, jump in events:
        if loc < -1e-9 or loc > total+1e-9:
            continue
        loc = min(max(float(loc), 0.0), total)
        xv.extend([loc, loc])
        vv.extend([current_v, current_v+jump])
        current_v += jump
    xv.append(total)
    vv.append(current_v)
    return x, M, np.asarray(xv), np.asarray(vv)

# ---------------- MOVING LOAD / CROSSING ENVELOPES ----------------
def crossing_envelope(model, train, section_x, n_steps=241):
    total = model["total"]
    start = -1.0
    end = total + train["tail"] + 1.0
    leads = np.linspace(start, end, int(n_steps))
    M, VL, VR = [], [], []
    for lead in leads:
        state = solve_train_position(model, train, lead)
        sec = section_response(state, section_x)
        M.append(sec["M"])
        VL.append(sec["VL"])
        VR.append(sec["VR"])
    M, VL, VR = np.asarray(M), np.asarray(VL), np.asarray(VR)
    abs_shear = np.maximum(np.abs(VL), np.abs(VR))
    i_pos = int(np.argmax(M))
    i_neg = int(np.argmin(M))
    i_sf = int(np.argmax(abs_shear))
    sf_face = "C−" if abs(VL[i_sf]) >= abs(VR[i_sf]) else "C+"
    sf_value = VL[i_sf] if sf_face == "C−" else VR[i_sf]
    return dict(
        leads=leads, M=M, VL=VL, VR=VR,
        peak_pos_M=float(M[i_pos]), peak_pos_M_lead=float(leads[i_pos]),
        peak_neg_M=float(M[i_neg]), peak_neg_M_lead=float(leads[i_neg]),
        peak_SF=float(abs_shear[i_sf]), peak_SF_value=float(sf_value),
        peak_SF_lead=float(leads[i_sf]), peak_SF_face=sf_face
    )


def influence_line(model, section_x, n_points=101):
    positions = np.linspace(0.0, model["total"], int(n_points))
    M, VL, VR = [], [], []
    unit_train = dict(axles=[dict(offset=0.0, force=1.0)])
    for xload in positions:
        state = solve_train_position(model, unit_train, xload)
        sec = section_response(state, section_x)
        M.append(sec["M"])
        VL.append(sec["VL"])
        VR.append(sec["VR"])
    return dict(x=positions, M=np.asarray(M), VL=np.asarray(VL), VR=np.asarray(VR))

# ---------------- PLOT FUNCTIONS ----------------
def beam_plot(model, lead, train, section_x):
    total = model["total"]
    sx = model["support_x"]
    labs = ["A", "B", "C"] if len(sx) == 3 else ["A", "B"]
    f = go.Figure()
    f.add_shape(type="line", x0=0, x1=total, y0=.20, y1=.20,
                line=dict(color="#17365D", width=8))
    for x, name in zip(sx, labs):
        f.add_trace(go.Scatter(x=[x], y=[.02], mode="markers",
            marker=dict(symbol="triangle-up", size=18, color="#64748b"),
            showlegend=False, hovertemplate=f"Support {name}<extra></extra>"))
        f.add_annotation(x=x, y=-.13, text=f"<b>{name}</b>", showarrow=False)

    colors = {"loco": "#1D4ED8", "wagon": "#64748B"}
    for seg in train["segments"]:
        x0, x1 = lead+seg["left"], lead+seg["right"]
        if x1 < 0 or x0 > total:
            continue
        x0, x1 = max(0.0, x0), min(total, x1)
        if x1 <= x0:
            continue
        color = colors[seg["kind"]]
        f.add_shape(type="rect", x0=x0, x1=x1, y0=.66, y1=1.02,
                    line=dict(color=color), fillcolor=color, opacity=.9)
        if x1-x0 > (2.0 if seg["kind"] == "loco" else 1.4):
            f.add_annotation(x=(x0+x1)/2, y=.84, text=seg["label"], showarrow=False,
                             font=dict(size=9, color="white"))

    axle_x, stem_x, stem_y, custom, labels = [], [], [], [], []
    for a in train["axles"]:
        xx = lead-a["offset"]
        if -1e-9 <= xx <= total+1e-9:
            xx = min(total, max(0.0, xx))
            axle_x.append(xx)
            custom.append([a["tonnes"], a["force"]])
            labels.append(f"{a['unit']} / axle {a['axle']}")
            stem_x += [xx, xx, None]
            stem_y += [.64, .27, None]
    if stem_x:
        f.add_trace(go.Scatter(x=stem_x, y=stem_y, mode="lines",
            line=dict(color="#D97706", width=1), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=axle_x, y=[.27]*len(axle_x), mode="markers",
            marker=dict(symbol="triangle-down", size=8, color="#D97706"),
            text=labels, customdata=custom,
            hovertemplate=("%{text}<br>Axle load: %{customdata[0]:.2f} t"
                           "<br>Applied force: %{customdata[1]:.1f} kN"
                           "<br>x = %{x:.2f} m<extra></extra>")))
    if 0 <= lead <= total:
        f.add_vline(x=lead, line_dash="dash", line_color="#DC2626")
        f.add_annotation(x=lead, y=1.15, text="LEAD AXLE", showarrow=False,
                         font=dict(color="#B91C1C", size=10))
    if 0 <= section_x <= total:
        f.add_vline(x=section_x, line_dash="dot", line_color="#7C3AED", line_width=2)
        f.add_annotation(x=section_x, y=1.08, text="EVALUATION SECTION", showarrow=False,
                         font=dict(color="#7C3AED", size=9))
    f.add_annotation(x=.99, y=1.19, xref="paper", yref="paper",
                     text="TRAIN DIRECTION  →  LEFT TO RIGHT", showarrow=False,
                     xanchor="right", font=dict(color="#0F766E", size=11))
    f.update_layout(title="TRAIN FORMATION, SUPPORTS AND AXLE POSITIONS",
        height=300, margin=dict(l=20, r=20, t=60, b=35), showlegend=False,
        xaxis=dict(title="Distance from left support A (m)", range=[0, total],
                   showgrid=True, gridcolor="#E5E7EB"),
        yaxis=dict(range=[-.25, 1.32], visible=False),
        plot_bgcolor="white", paper_bgcolor="white")
    return f


def sfd_bmd_plot(model, state, section_x):
    x, M, xv, V = current_diagrams(model, state)
    f = make_subplots(rows=1, cols=2,
        subplot_titles=("SHEAR FORCE DIAGRAM (SFD)", "BENDING MOMENT DIAGRAM (BMD)"),
        horizontal_spacing=.13)
    f.add_trace(go.Scatter(x=xv, y=V, mode="lines",
        line=dict(color="#2563EB", width=2.4), fill="tozeroy",
        fillcolor="rgba(37,99,235,.12)", name="SFD"), row=1, col=1)
    f.add_trace(go.Scatter(x=x, y=M, mode="lines",
        line=dict(color="#DC2626", width=2.4), fill="tozeroy",
        fillcolor="rgba(220,38,38,.12)", name="BMD"), row=1, col=2)
    f.add_hline(y=0, line_color="#111827", row=1, col=1)
    f.add_hline(y=0, line_color="#111827", row=1, col=2)
    # Mark the requested evaluation section on both current diagrams.
    f.add_vline(x=float(section_x), line_dash="dash", line_color="#7C3AED",
                line_width=1.6, row=1, col=1)
    f.add_vline(x=float(section_x), line_dash="dash", line_color="#7C3AED",
                line_width=1.6, row=1, col=2)
    f.update_xaxes(title_text="Bridge position (m)", showgrid=True, gridcolor="#E5E7EB")
    f.update_yaxes(title_text="Shear (kN)", row=1, col=1)
    f.update_yaxes(title_text="Moment (kN·m), sagging +", row=1, col=2)
    f.update_layout(height=430, margin=dict(l=45, r=30, t=70, b=40),
                    showlegend=False, plot_bgcolor="white", paper_bgcolor="white")
    return f, x, M, xv, V


def envelope_plot(env, lead, beam_type, section_label):
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.13,
        subplot_titles=(f"BM AT {section_label} DURING TRAIN PASSAGE",
                        f"SF AT {section_label} — LEFT AND RIGHT FACES"))
    f.add_trace(go.Scatter(x=env["leads"], y=env["M"], mode="lines",
        line=dict(color="#DC2626", width=2.5), name="Section BM"), row=1, col=1)
    f.add_trace(go.Scatter(x=env["leads"], y=env["VL"], mode="lines",
        line=dict(color="#2563EB", width=2), name="V−"), row=2, col=1)
    f.add_trace(go.Scatter(x=env["leads"], y=env["VR"], mode="lines",
        line=dict(color="#0F766E", width=2, dash="dash"), name="V+"), row=2, col=1)
    f.add_vline(x=lead, line_dash="dot", line_color="#111827")
    f.add_vline(x=env["peak_pos_M_lead"], line_dash="dash", line_color="#DC2626")
    f.add_vline(x=env["peak_SF_lead"], line_dash="dash", line_color="#2563EB")
    f.update_xaxes(title_text="Lead axle position from support A (m)", row=2, col=1,
                   showgrid=True, gridcolor="#E5E7EB")
    f.update_yaxes(title_text="BM (kN·m)", row=1, col=1)
    f.update_yaxes(title_text="SF (kN)", row=2, col=1)
    f.update_layout(height=540, margin=dict(l=50, r=25, t=75, b=45),
                    legend=dict(orientation="h", y=1.08),
                    plot_bgcolor="white", paper_bgcolor="white")
    return f


def influence_plot(il, section_label):
    f = make_subplots(rows=1, cols=2,
        subplot_titles=(f"BM IL — {section_label}",
                        f"SF IL — {section_label}"))
    f.add_trace(go.Scatter(x=il["x"], y=il["M"], mode="lines",
        line=dict(color="#DC2626", width=2.5), fill="tozeroy",
        fillcolor="rgba(220,38,38,.12)", name="Moment IL"), row=1, col=1)
    f.add_trace(go.Scatter(x=il["x"], y=il["VL"], mode="lines",
        line=dict(color="#2563EB", width=2.5), name="Shear IL, left face"), row=1, col=2)
    f.add_trace(go.Scatter(x=il["x"], y=il["VR"], mode="lines",
        line=dict(color="#0F766E", width=2, dash="dash"), name="Shear IL, right face"), row=1, col=2)
    f.update_xaxes(title_text="Unit axle position (m)")
    f.update_yaxes(title_text="Moment ordinate (m)", row=1, col=1)
    f.update_yaxes(title_text="Shear ordinate", row=1, col=2)
    f.update_layout(height=360, margin=dict(l=45, r=25, t=65, b=45),
                    legend=dict(orientation="h", y=-.22),
                    plot_bgcolor="white", paper_bgcolor="white")
    return f

# ---------------- SECTION LOCATION / RESPONSE TABLES ----------------
def section_location(span_selection, local_x, model):
    """Convert selected span and local distance to global bridge coordinate."""
    lengths = model["lengths"]
    try:
        idx = int(str(span_selection).split()[-1]) - 1
    except (ValueError, IndexError):
        idx = 0
    # Gracefully fall back to Span 1 during a beam-system switch.
    idx = max(0, min(idx, len(lengths)-1))
    starts = np.cumsum([0.0] + lengths[:-1]).tolist()
    local = min(max(float(local_x), 0.0), float(lengths[idx]))
    return float(starts[idx] + local)


def location_controls(beam_type, L1, L2, selected_span, current_local):
    """Refresh span choices and local-coordinate slider limits."""
    lengths = [float(L1)] if beam_type == "Simply supported (1 span)" else [float(L1), float(L2)]
    choices = [f"Span {i}" for i in range(1, len(lengths)+1)]
    choice = selected_span if selected_span in choices else "Span 1"
    idx = choices.index(choice)
    return (gr.update(choices=choices, value=choice),
            gr.update(minimum=0, maximum=lengths[idx],
                      value=min(max(float(current_local), 0.0), lengths[idx])))


def local_location_limit(span_selection, beam_type, L1, L2, current_local):
    lengths = [float(L1)] if beam_type == "Simply supported (1 span)" else [float(L1), float(L2)]
    try:
        idx = int(str(span_selection).split()[-1]) - 1
    except (ValueError, IndexError):
        idx = 0
    idx = max(0, min(idx, len(lengths)-1))
    return gr.update(minimum=0, maximum=lengths[idx],
                     value=min(max(float(current_local), 0.0), lengths[idx]))


def make_section_table(state, model):
    rows = []
    starts = 0.0
    for i, Ls in enumerate(model["lengths"], start=1):
        xx = starts+Ls/2
        r = section_response(state, xx)
        rows.append({"Section": f"Span {i} midspan", "x (m)": xx,
                     "BM (kN·m)": r["M"], "SF left (kN)": r["VL"],
                     "SF right (kN)": r["VR"]})
        starts += Ls
    return pd.DataFrame(rows).round(3)

# ---------------- MAIN APP CALLBACK ----------------
def run_app(beam_type, L1, L2, EI, nper, eval_span, eval_local_x,
            engine, wagon, nw, load_case, custom_t, daf, lead,
            loco_t, bc, wb, pitch, body, sweep_steps):

    spans = [L1] if beam_type == "Simply supported (1 span)" else [L1, L2]
    model = prepare_beam(beam_type, spans, EI, int(nper))
    train = build_train(engine, wagon, int(nw), load_case, custom_t, daf,
                        loco_t, bc, wb, pitch, body)
    sec_x = section_location(eval_span, eval_local_x, model)
    try:
        eval_idx = int(str(eval_span).split()[-1]) - 1
    except (ValueError, IndexError):
        eval_idx = 0
    eval_idx = max(0, min(eval_idx, len(model["lengths"])-1))
    local_display = min(max(float(eval_local_x), 0.0), model["lengths"][eval_idx])
    section_label = (f"{eval_span} at {local_display:.3f} m from its left support "
                     f"(global x = {sec_x:.3f} m)")
    state = solve_train_position(model, train, lead)
    sec = section_response(state, sec_x)
    env = crossing_envelope(model, train, sec_x, int(sweep_steps))

    x, M, xv, V = current_diagrams(model, state)
    current_max_pos = float(np.max(M))
    current_max_neg = float(np.min(M))
    current_max_pos_x = float(x[int(np.argmax(M))])
    current_max_neg_x = float(x[int(np.argmin(M))])

    support_labels = ["A", "B", "C"] if len(model["support_x"]) == 3 else ["A", "B"]
    support_rows = []
    for name, sx, reaction in zip(support_labels, model["support_x"], state["support_reactions"]):
        moment_at_support = section_response(state, float(sx))["M"]
        support_rows.append({"Support": name, "Position (m)": sx,
                             "Vertical reaction (kN)": reaction,
                             "Beam moment (kN·m)": moment_at_support})
    support_df = pd.DataFrame(support_rows).round(3)

    section_df = make_section_table(state, model)
    axle_rows = []
    for a in train["axles"]:
        xx = lead-a["offset"]
        axle_rows.append({"Vehicle": a["unit"], "Axle": a["axle"],
            "Offset behind lead (m)": a["offset"], "Current x (m)": xx,
            "Axle load (t)": a["tonnes"], "Applied force (kN)": a["force"],
            "On bridge": bool(-1e-9 <= xx <= model["total"]+1e-9)})
    all_axles = pd.DataFrame(axle_rows)
    active_df = all_axles[all_axles["On bridge"]].copy()
    if not active_df.empty:
        active_df = active_df.sort_values("Current x (m)").round(3)
    else:
        active_df = pd.DataFrame(columns=all_axles.columns)

    metrics = f"""### Live response at selected section
**Evaluation section:** {section_label}

| Current BM | Current SF (left face) | Current SF (right face) | Axles on bridge |
|---:|---:|---:|---:|
| **{sec['M']:,.2f} kN·m** | **{sec['VL']:,.2f} kN** | **{sec['VR']:,.2f} kN** | **{state['active_axles']}** |

| Maximum positive BM during crossing | Most negative BM during crossing | Maximum absolute SF during crossing |
|---:|---:|---:|
| **{env['peak_pos_M']:,.2f} kN·m** | **{env['peak_neg_M']:,.2f} kN·m** | **{env['peak_SF']:,.2f} kN ({env['peak_SF_face']})** |

| Lead axle position at +BM peak | Lead axle position at −BM peak | Lead axle position at SF peak |
|---:|---:|---:|
| **{env['peak_pos_M_lead']:.2f} m** | **{env['peak_neg_M_lead']:.2f} m** | **{env['peak_SF_lead']:.2f} m** |

**Current whole-bridge BM extremes:** +{current_max_pos:,.2f} kN·m at x = {current_max_pos_x:.2f} m; {current_max_neg:,.2f} kN·m at x = {current_max_neg_x:.2f} m.
"""

    # Influence line for the selected output section.
    il = influence_line(model, sec_x, n_points=201)
    il_df = pd.DataFrame({
        "Unit axle position (m)": il["x"],
        "BM influence-line ordinate (m)": il["M"],
        "SF IL left-face ordinate": il["VL"],
        "SF IL right-face ordinate": il["VR"]
    })

    beam_fig = beam_plot(model, lead, train, sec_x)
    diagrams_fig, _, _, _, _ = sfd_bmd_plot(model, state, sec_x)
    envelope_fig = envelope_plot(env, lead, beam_type, section_label)
    il_fig = influence_plot(il, section_label)

    mass_md = f"""### Train composition and model summary
- **Beam system:** {beam_type}
- **Active span lengths:** {', '.join(f'{v:.2f} m' for v in model['lengths'])}; total length = **{model['total']:.2f} m**
- **EI:** {EI:,.0f} kN·m² (uniform in all active spans)
- **Locomotive:** {engine}; {sum(a['kind']=='Loco' for a in train['axles'])} axles at {loco_t:.2f} t/axle
- **Wagons:** {wagon} × {int(nw)}; four axles per wagon at {train['wagon_t']:.2f} t/axle
- **Train axle mass represented:** {train['mass']:,.2f} t (before dynamic multiplier)
- **User-selected dynamic multiplier:** {daf:.2f}
- **Evaluation section for IL / BM / SF:** {section_label}
- **Lead axle:** x = {lead:.2f} m from A; direction is left to right
- **Axles currently on bridge:** {state['active_axles']}; load currently on bridge = {state['active_load']:,.2f} kN
- **Vertical equilibrium residual:** {state['reaction_residual']:.6f} kN
- **FE mesh:** {int(nper)} elements per active span; {len(model['node_x'])-1} total elements.
"""

    notes = f"""### Engineering assumptions and data basis

- Euler–Bernoulli beam FE model; prismatic beam with uniform EI; small displacement and linear elastic response. Vertical translations are restrained at supports; support rotations are free.
- For the two-span option, the beam is continuous over supports A–B–C. Both span lengths are independently editable. Intermediate support moments are therefore included in the BMD.
- Axle loads are applied as consistent point-load vectors at their actual moving positions within the beam elements. The shear and moment plots are recovered by section equilibrium using the FE support reactions and axle forces.
- Mid-section shear is reported on both faces (left and right) because the shear has a jump if an axle lies exactly at the evaluation section.
- **WAG-9 Twin:** two idealised Co-Co locomotive patterns; **WAG-12 (WAG-12B geometry):** 8-axle two-section pattern reconstructed from the nominal bogie arrangement. Confirm the approved locomotive GA drawing.
- **BOXN** and **BOBO / BOBRN hopper proxy** geometry defaults are editable. Confirm wagon subtype and approved wagon drawing before project use.
- The uploaded slide distinguishes the BOXNHL drawing reference of **22.9 t/axle** from the **32.5 t/axle DFC design-load** scenario. These remain selectable wagon load bases; the load selection does not automatically change wagon geometry. The slide's BOXNHL bogie-centre spacing is 6.690 m and within-bogie wheelbase is 2.000 m.
- The dynamic multiplier is a user-selected scalar only. This is **not** a speed-dependent dynamic vehicle–bridge interaction analysis. Suspension, track irregularity, train speed, resonance, braking/traction longitudinal actions, fatigue and code design checks are not modelled.
- The two-span response depends on EI and span-length ratios. The model assumes the same EI for all active spans; local stiffness changes can be introduced in a later version if required.

**Before project use:** verify locomotive and wagon axle coordinates, axle loads (loaded/empty), coupling geometry, span idealisation, EI distribution, support conditions, dynamic allowance and applicable railway bridge design criteria against approved project documents.
"""

    # Create detailed workbook.
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
    tmp.close()
    diagram_df = pd.DataFrame({"Position (m)": x, "Bending moment (kN·m)": M})
    # Preserve the shear event coordinates and ordinates in separate columns.
    sfd_df = pd.DataFrame({"SFD position (m)": xv, "Shear force (kN)": V})
    env_df = pd.DataFrame({"Lead axle position (m)": env["leads"],
        "Selected-section BM (kN·m)": env["M"],
        "Selected-section SF left (kN)": env["VL"],
        "Selected-section SF right (kN)": env["VR"]})
    with pd.ExcelWriter(tmp.name, engine="openpyxl") as writer:
        all_axles.to_excel(writer, sheet_name="All_train_axles", index=False)
        active_df.to_excel(writer, sheet_name="Axles_on_bridge", index=False)
        diagram_df.to_excel(writer, sheet_name="Current_BMD", index=False)
        sfd_df.to_excel(writer, sheet_name="Current_SFD", index=False)
        env_df.to_excel(writer, sheet_name="Crossing_envelope", index=False)
        support_df.to_excel(writer, sheet_name="Support_results", index=False)
        section_df.to_excel(writer, sheet_name="Span_midpoint_results", index=False)
        il_df.to_excel(writer, sheet_name="Selected_section_IL", index=False)
        pd.DataFrame({"Input": ["Beam system", "Span 1 (m)", "Span 2 (m)",
            "EI (kN·m²)", "Elements per span", "Evaluation span", "Local evaluation distance (m)", "Evaluation x from A (m)",
            "Locomotive", "Wagon type", "Wagon count", "Wagon load case", "Custom wagon axle load (t)",
            "Wagon axle load used (t)", "Locomotive axle load (t)", "Dynamic multiplier", "Lead axle x (m)",
            "Bogie centres (m)", "Bogie wheelbase (m)", "Wagon pitch (m)", "Wagon body length (m)"],
            "Value": [beam_type, L1, L2 if len(model['lengths'])>1 else None,
                EI, nper, eval_span, eval_local_x, sec_x,
                engine, wagon, nw, load_case, custom_t, train['wagon_t'], loco_t, daf, lead,
                bc, wb, pitch, body]}).to_excel(writer, sheet_name="Inputs_and_summary", index=False)

    return (beam_fig, metrics, diagrams_fig, support_df, section_df,
            envelope_fig, il_fig, active_df, mass_md, notes, tmp.name)

# ---------------- UI HELPERS ----------------
def wagon_defaults(w):
    p = WAGONS[w]
    return tuple(gr.update(value=p[k]) for k in ["bc", "wb", "pitch", "body"])

def loco_default(e):
    return gr.update(value=20.5 if e == "WAG-9 Twin" else 22.5)

def span_visibility(bt):
    show = bt == "Two-span continuous"
    return gr.update(visible=show)

def critical(which, beam_type, L1, L2, EI, nper, eval_span, eval_local_x,
             engine, wagon, nw, load_case, custom_t, daf, loco_t,
             bc, wb, pitch, body, sweep_steps):
    spans = [L1] if beam_type == "Simply supported (1 span)" else [L1, L2]
    model = prepare_beam(beam_type, spans, EI, int(nper))
    train = build_train(engine, wagon, int(nw), load_case, custom_t,
                        daf, loco_t, bc, wb, pitch, body)
    sx = section_location(eval_span, eval_local_x, model)
    env = crossing_envelope(model, train, sx, int(sweep_steps))
    if which == "positive BM":
        val = env["peak_pos_M_lead"]
    elif which == "negative BM":
        val = env["peak_neg_M_lead"]
    else:
        val = env["peak_SF_lead"]
    return gr.update(value=float(val))

# ---------------- GRADIO WEB APPLICATION ----------------
css = """.gradio-container{max-width:1700px!important;margin:auto!important} #title{text-align:center;margin-bottom:0} #subtitle{text-align:center;color:#64748b;margin-bottom:12px}"""

with gr.Blocks(title="Moving Train Load — Simply Supported and Two-Span Continuous Beam",
               theme=gr.themes.Soft(), css=css) as app:
    gr.Markdown("# Moving Train Load — Bridge Response Dashboard", elem_id="title")
    gr.Markdown("WAG-9 Twin / WAG-12 · BOXN / BOBO · Simply supported or two-span continuous · Moving axle loads",
                elem_id="subtitle")

    with gr.Row():
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("## Beam system and geometry")
            beam_type = gr.Radio(
                ["Simply supported (1 span)", "Two-span continuous"],
                value="Simply supported (1 span)", label="Structural system")
            L1 = gr.Slider(5, 60, value=20, step=.5, label="Span 1 length L1 (m)")
            L2 = gr.Slider(5, 60, value=20, step=.5, label="Span 2 length L2 (m)", visible=False)
            EI = gr.Slider(5000, 250000, value=30000, step=1000,
                           label="Uniform flexural rigidity EI (kN·m²)")
            nper = gr.Slider(6, 30, value=12, step=2,
                             label="Finite elements per span")
            gr.Markdown("### Evaluation location for IL / BM / SF")
            eval_span = gr.Dropdown(
                ["Span 1"], value="Span 1", label="Select span containing evaluation section")
            eval_local_x = gr.Slider(
                0, 20, value=10, step=.05,
                label="Distance from left support of selected span (m)")
            gr.Markdown("*The influence line and corresponding moving-train BM/SF are calculated at this exact section. For a continuous beam, select Span 1 or Span 2 and set the local distance from its left support.*")
            sweep_steps = gr.Slider(101, 401, value=241, step=20,
                                    label="Train-crossing envelope resolution")

            gr.Markdown("## Train configuration")
            engine = gr.Dropdown(["WAG-9 Twin", "WAG-12 (WAG-12B geometry)"],
                                 value="WAG-9 Twin", label="Locomotive type")
            wagon = gr.Dropdown(list(WAGONS), value="BOXN", label="Wagon type")
            nw = gr.Slider(1, 40, value=20, step=1, label="Number of wagons")
            load_case = gr.Dropdown(LOAD_CASES, value=LOAD_CASES[0],
                                    label="Wagon axle-load basis")
            custom_t = gr.Slider(10, 40, value=20.32, step=.1,
                                 label="Custom wagon axle load (t)")
            loco_t = gr.Slider(15, 30, value=20.5, step=.1,
                               label="Locomotive axle load (t)")
            daf = gr.Slider(1.0, 1.8, value=1.0, step=.05,
                            label="User-selected dynamic multiplier")

            gr.Markdown("## Moving train position")
            lead = gr.Slider(-100, 1000, value=15, step=.25,
                label="LEAD AXLE position x (m from support A)")
            gr.Markdown("*Lead axle is the front-most axle of the leading locomotive. Increasing x moves the train from left to right.*")
            jump_pos = gr.Button("Go to peak positive BM", variant="primary")
            jump_neg = gr.Button("Go to peak negative BM")
            jump_sf = gr.Button("Go to peak absolute SF")
            reset = gr.Button("Reset lead axle to x = 0")

            with gr.Accordion("Advanced wagon geometry — editable", open=False):
                bc = gr.Slider(5, 9, value=6.524, step=.001, label="Bogie-centre spacing (m)")
                wb = gr.Slider(1, 3.5, value=2.0, step=.01, label="Wheelbase within bogie (m)")
                pitch = gr.Slider(8, 16, value=10.713, step=.001, label="Wagon coupler pitch (m)")
                body = gr.Slider(8, 15, value=9.784, step=.001, label="Wagon body length (m)")
            run = gr.Button("Update train analysis", variant="secondary")

        with gr.Column(scale=3, min_width=680):
            with gr.Tabs():
                with gr.Tab("Live train crossing"):
                    bplot = gr.Plot(label="Beam, supports, train and axle positions")
                    metrics = gr.Markdown()
                    dbplot = gr.Plot(label="Current SFD and BMD side by side")
                    reactions = gr.Dataframe(label="Support reactions and support moments", interactive=False)
                    span_results = gr.Dataframe(label="Response at each span midpoint", interactive=False)
                with gr.Tab("Train passage envelope"):
                    envplot = gr.Plot(label="Selected-location BM and SF as train crosses")
                    ilplot = gr.Plot(label="Selected-location influence lines")
                with gr.Tab("Axle data, report and assumptions"):
                    mass = gr.Markdown()
                    active = gr.Dataframe(label="Axles currently on the bridge", interactive=False)
                    xlsx = gr.File(label="Download complete Excel analysis workbook")
                    notes = gr.Markdown()

    inputs = [beam_type, L1, L2, EI, nper, eval_span, eval_local_x,
              engine, wagon, nw, load_case, custom_t, daf, lead, loco_t,
              bc, wb, pitch, body, sweep_steps]
    outputs = [bplot, metrics, dbplot, reactions, span_results,
               envplot, ilplot, active, mass, notes, xlsx]

    beam_type.change(span_visibility, inputs=[beam_type], outputs=[L2])
    beam_type.change(location_controls,
        inputs=[beam_type, L1, L2, eval_span, eval_local_x],
        outputs=[eval_span, eval_local_x])
    for span_control in [L1, L2]:
        span_control.change(location_controls,
            inputs=[beam_type, L1, L2, eval_span, eval_local_x],
            outputs=[eval_span, eval_local_x])
    eval_span.change(local_location_limit,
        inputs=[eval_span, beam_type, L1, L2, eval_local_x],
        outputs=[eval_local_x])
    wagon.change(wagon_defaults, inputs=[wagon], outputs=[bc, wb, pitch, body])
    engine.change(loco_default, inputs=[engine], outputs=[loco_t])
    for comp in inputs:
        comp.change(run_app, inputs=inputs, outputs=outputs)
    run.click(run_app, inputs=inputs, outputs=outputs)

    crit_inputs = [beam_type, L1, L2, EI, nper, eval_span, eval_local_x,
                   engine, wagon, nw, load_case, custom_t, daf, loco_t,
                   bc, wb, pitch, body, sweep_steps]
    jump_pos.click(fn=lambda *a: critical("positive BM", *a), inputs=crit_inputs, outputs=[lead])
    jump_neg.click(fn=lambda *a: critical("negative BM", *a), inputs=crit_inputs, outputs=[lead])
    jump_sf.click(fn=lambda *a: critical("SF", *a), inputs=crit_inputs, outputs=[lead])
    reset.click(fn=lambda: gr.update(value=0), outputs=[lead])
    app.load(run_app, inputs=inputs, outputs=outputs)

port = int(os.environ.get("PORT", "10000"))
app.queue().launch(
    server_name="0.0.0.0",
    server_port=port,
    share=False,
    show_error=True,
)
