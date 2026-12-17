"""Interactive 3D Solar System orbit selector built with st.components.v2."""

from __future__ import annotations

import streamlit as st

SOLAR_SYSTEM_HTML = """
<link href="https://api.fontshare.com/v2/css?f[]=synonym@400,500,600,700&f[]=author@400,500,600,700&display=swap" rel="stylesheet">
<div class="helios-shell">
  <div class="helios-topbar">
    <div class="helios-title">
      <span class="helios-dot"></span>
      <span class="helios-title-text">HELIOS 3D ORBITAL EXPLORER</span>
      <span class="helios-sub">Drag Earth along 3D orbit · Drag background to tilt/rotate 3D camera · Scroll to zoom</span>
    </div>
    <div class="helios-controls">
      <label class="helios-lbl">Year:
        <select id="hs-year" class="helios-select"></select>
      </label>
      <button id="hs-play" class="helios-btn" type="button">Play Orbit</button>
      <button id="hs-reset-cam" class="helios-btn" type="button">Reset 3D View</button>
      <button data-jump="2003-11-20" class="helios-btn hs-preset" type="button">Nov 2003 (-422 nT)</button>
      <button data-jump="2003-10-29" class="helios-btn hs-preset" type="button">Halloween 2003</button>
      <button data-jump="2015-03-17" class="helios-btn hs-preset" type="button">St. Patrick's 2015</button>
    </div>
  </div>

  <div class="helios-main">
    <div class="helios-canvas-wrap">
      <canvas id="hs-canvas"></canvas>
      <div id="hs-hint" class="helios-hint">Drag Earth/orbit = change date · Drag space = 3D rotate/tilt · Wheel = zoom</div>
    </div>

    <div class="helios-hud">
      <div class="hud-card hud-date-card">
        <div class="hud-kicker">EARTH 3D ORBITAL TIMESTAMP</div>
        <div id="hud-date" class="hud-date">---- -- --</div>
        <div id="hud-doy" class="hud-sub">DOY --- · Heliolongitude ---°</div>
        <div id="hud-badge" class="hud-badge quiet">QUIET SOLAR WIND</div>
      </div>

      <div class="hud-grid">
        <div class="hud-stat"><span class="hud-lbl">Flow Speed Vsw</span><span id="hud-vsw" class="hud-val">-- km/s</span></div>
        <div class="hud-stat"><span class="hud-lbl">Proton Density Np</span><span id="hud-np" class="hud-val">-- cm⁻³</span></div>
        <div class="hud-stat"><span class="hud-lbl">IMF |B|</span><span id="hud-b" class="hud-val">-- nT</span></div>
        <div class="hud-stat"><span class="hud-lbl">IMF Bz (GSM)</span><span id="hud-bz" class="hud-val">-- nT</span></div>
        <div class="hud-stat"><span class="hud-lbl">Mahalanobis D</span><span id="hud-mahal" class="hud-val">--</span></div>
        <div class="hud-stat"><span class="hud-lbl">Kyoto Dst</span><span id="hud-dst" class="hud-val">-- nT</span></div>
      </div>

      <div class="hud-card hud-legend">
        <div class="hud-kicker">3D ORBIT ANOMALY MARKERS</div>
        <div class="legend-items">
          <span><i style="background:#ff4d4f"></i>ICME</span>
          <span><i style="background:#ffa940"></i>CIR</span>
          <span><i style="background:#73d13d"></i>SIR</span>
          <span><i style="background:#b37feb"></i>Mixed</span>
          <span><i style="background:#36cfc9"></i>HSS</span>
          <span><i style="background:#8c9bab"></i>Other</span>
        </div>
      </div>
    </div>
  </div>
</div>
"""

SOLAR_SYSTEM_CSS = """
@import url('https://api.fontshare.com/v2/css?f[]=synonym@400,500,600,700&f[]=author@400,500,600,700&display=swap');

:host, .helios-shell {
  font-family: 'Author', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  color: #ffffff;
}
.helios-shell {
  background: #000000;
  border: 1px solid rgba(34, 197, 94, 0.35);
  border-radius: 14px;
  padding: 12px 14px;
  box-shadow: 0 10px 32px rgba(0, 0, 0, 0.8);
}
.helios-topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
}
.helios-title {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.helios-title-text {
  font-family: 'Synonym', sans-serif;
  font-weight: 700;
  font-size: 14px;
  letter-spacing: 0.06em;
  color: #22c55e;
}
.helios-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #22c55e;
  box-shadow: 0 0 10px #22c55e;
}
.helios-sub {
  font-family: 'Author', sans-serif;
  font-weight: 400;
  font-size: 13px;
  letter-spacing: 0;
  color: #d4d4d8;
  margin-left: 4px;
}
.helios-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}
.helios-lbl {
  font-size: 13px;
  color: #ffffff;
  display: flex;
  align-items: center;
  gap: 5px;
}
.helios-select, .helios-btn {
  background: #0a0a0a;
  color: #ffffff;
  border: 1px solid rgba(255, 255, 255, 0.25);
  border-radius: 7px;
  padding: 4px 9px;
  font-size: 13px;
  font-family: 'Author', sans-serif;
  cursor: pointer;
}
.helios-btn:hover, .helios-select:hover {
  background: #14261a;
  border-color: #22c55e;
}
.helios-btn.active {
  background: #22c55e;
  color: #000000;
  font-weight: 600;
  border-color: #22c55e;
}
.helios-main {
  display: grid;
  grid-template-columns: minmax(340px, 1.5fr) minmax(250px, 0.85fr);
  gap: 14px;
  align-items: stretch;
}
@media (max-width: 820px) {
  .helios-main { grid-template-columns: 1fr; }
}
.helios-canvas-wrap {
  position: relative;
  min-height: 450px;
  background: #000000;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 12px;
  overflow: hidden;
}
#hs-canvas {
  width: 100%;
  height: 450px;
  display: block;
  cursor: grab;
  touch-action: none;
}
#hs-canvas.dragging { cursor: grabbing; }
.helios-hint {
  position: absolute;
  bottom: 8px;
  left: 12px;
  font-size: 12px;
  color: rgba(255, 255, 255, 0.82);
  pointer-events: none;
  background: rgba(0, 0, 0, 0.72);
  padding: 2px 7px;
  border-radius: 6px;
}
.helios-hud {
  display: flex;
  flex-direction: column;
  gap: 10px;
  justify-content: space-between;
}
.hud-card {
  background: #080808;
  border: 1px solid rgba(255, 255, 255, 0.18);
  border-radius: 10px;
  padding: 10px 12px;
}
.hud-kicker {
  font-family: 'Synonym', sans-serif;
  font-size: 10.5px;
  letter-spacing: 0.08em;
  color: #22c55e;
  font-weight: 600;
  margin-bottom: 4px;
}
.hud-date {
  font-size: 22px;
  font-weight: 700;
  color: #ffffff;
  font-family: 'Author', sans-serif;
  font-variant-numeric: tabular-nums;
}
.hud-sub {
  font-size: 13px;
  color: #e4e4e7;
  margin-top: 2px;
}
.hud-badge {
  display: inline-block;
  margin-top: 8px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
}
.hud-badge.quiet { background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.45); }
.hud-badge.anom { background: rgba(250, 173, 20, 0.20); color: #ffd666; border: 1px solid rgba(250, 173, 20, 0.55); }
.hud-badge.storm { background: rgba(246, 65, 55, 0.22); color: #ff8a84; border: 1px solid rgba(246, 65, 55, 0.65); }
.hud-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.hud-stat {
  background: #080808;
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 9px;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.hud-lbl { font-size: 12px; color: #d4d4d8; }
.hud-val {
  font-size: 16px;
  font-weight: 600;
  color: #ffffff;
  font-family: 'Author', sans-serif;
  font-variant-numeric: tabular-nums;
}
.legend-items {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 12.5px;
  color: #ffffff;
}
.legend-items span { display: inline-flex; align-items: center; gap: 5px; }
.legend-items i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
"""

SOLAR_SYSTEM_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data) return;

  const canvas = parentElement.querySelector("#hs-canvas");
  const yearSel = parentElement.querySelector("#hs-year");
  const playBtn = parentElement.querySelector("#hs-play");
  const resetCamBtn = parentElement.querySelector("#hs-reset-cam");
  const presetBtns = parentElement.querySelectorAll(".hs-preset");

  const hudDate = parentElement.querySelector("#hud-date");
  const hudDoy = parentElement.querySelector("#hud-doy");
  const hudBadge = parentElement.querySelector("#hud-badge");
  const hudVsw = parentElement.querySelector("#hud-vsw");
  const hudNp = parentElement.querySelector("#hud-np");
  const hudB = parentElement.querySelector("#hud-b");
  const hudBz = parentElement.querySelector("#hud-bz");
  const hudMahal = parentElement.querySelector("#hud-mahal");
  const hudDst = parentElement.querySelector("#hud-dst");

  const days = data.days || [];
  const events = data.events || [];
  const years = data.years || [];
  let selectedDate = data.selected_date || (days.length ? days[0].date : "");
  let selectedYear = Number(data.selected_year || (years.length ? years[0] : 2003));

  yearSel.innerHTML = "";
  for (const y of years) {
    const opt = document.createElement("option");
    opt.value = String(y);
    opt.textContent = String(y);
    if (Number(y) === selectedYear) opt.selected = true;
    yearSel.appendChild(opt);
  }

  let currentIdx = Math.max(0, days.findIndex((d) => d.date === selectedDate));
  if (currentIdx < 0) currentIdx = 0;

  // 3D Camera state (persisted per window object so reruns keep camera angle)
  const camState = (window.__helios3DCam = window.__helios3DCam || {
    yaw: -0.68,
    pitch: 0.58,
    zoom: 1.0,
  });

  let dragMode = null; // "earth" | "camera" | null
  let lastPtrX = 0;
  let lastPtrY = 0;
  let playing = false;
  let animPhase = 0;
  let rafId = 0;
  let lastTick = performance.now();

  // Deterministic 3D starfield dome
  const stars = [];
  let seed = 4242;
  function rand() {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  }
  for (let i = 0; i < 160; i++) {
    const theta = rand() * Math.PI * 2;
    const phi = Math.acos(2 * rand() - 1);
    const rad = 2.6 + rand() * 1.4;
    stars.push({
      x: rad * Math.sin(phi) * Math.cos(theta),
      y: rad * Math.sin(phi) * Math.sin(theta),
      z: rad * Math.cos(phi),
      r: 0.6 + rand() * 1.3,
      a: 0.25 + rand() * 0.65,
    });
  }

  const CLASS_COLORS = {
    ICME: "#ff4d4f",
    CIR: "#ffa940",
    SIR: "#73d13d",
    Mixed: "#b37feb",
    HSS: "#36cfc9",
    "Shock-driven": "#ff85c0",
    Unclassified: "#8c9bab",
  };

  function angleFromIdx(idx) {
    const n = Math.max(days.length, 1);
    return -Math.PI / 2 + (idx / n) * Math.PI * 2;
  }

  function idxFromAngle(theta) {
    const n = Math.max(days.length, 1);
    let norm = (theta + Math.PI / 2) / (Math.PI * 2);
    norm = ((norm % 1) + 1) % 1;
    return Math.min(n - 1, Math.max(0, Math.round(norm * (n - 1))));
  }

  function updateHud() {
    const d = days[currentIdx];
    if (!d) return;
    const deg = ((currentIdx / Math.max(days.length, 1)) * 360).toFixed(1);
    hudDate.textContent = d.date;
    hudDoy.textContent = `DOY ${currentIdx + 1} / ${days.length} · Orbit Angle ${deg}°`;
    hudVsw.textContent = d.vsw != null ? `${d.vsw.toFixed(0)} km/s` : "N/A";
    hudNp.textContent = d.np != null ? `${d.np.toFixed(1)} cm⁻³` : "N/A";
    hudB.textContent = d.b != null ? `${d.b.toFixed(1)} nT` : "N/A";
    hudBz.textContent = d.bz != null ? `${d.bz.toFixed(1)} nT` : "N/A";
    hudMahal.textContent = d.mahal != null ? `${d.mahal.toFixed(2)}` : "N/A";
    hudDst.textContent = d.dst != null ? `${d.dst.toFixed(0)} nT` : "N/A";

    if (d.dst != null && d.dst <= -50) {
      hudBadge.className = "hud-badge storm";
      hudBadge.textContent = `${d.cls || "ANOMALY"} · STORM (Dst ${d.dst.toFixed(0)} nT)`;
    } else if (d.flagged) {
      hudBadge.className = "hud-badge anom";
      hudBadge.textContent = `ANOMALY DETECTED · ${d.cls || "Flagged"}`;
    } else {
      hudBadge.className = "hud-badge quiet";
      hudBadge.textContent = "QUIET SOLAR WIND";
    }
  }

  // 3D Projection helpers (world units normalized so Earth orbit radius = 1.0)
  function getCameraBasis() {
    const ca = Math.cos(camState.yaw);
    const sa = Math.sin(camState.yaw);
    const cb = Math.cos(camState.pitch);
    const sb = Math.sin(camState.pitch);
    return {
      u: [-sa, ca, 0],
      v: [-ca * sb, -sa * sb, cb],
      f: [ca * cb, sa * cb, sb],
      ca, sa, cb, sb,
    };
  }

  function getViewMetrics() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const W = Math.max(300, Math.round(rect.width * dpr));
    const H = Math.max(380, Math.round(rect.height * dpr));
    const scale = Math.min(W, H) * 0.34 * camState.zoom;
    return { W, H, cx: W / 2, cy: H / 2, scale, dCam: 3.8, dpr, rect };
  }

  function project3D(x, y, z, basis, m) {
    const ux = x * basis.u[0] + y * basis.u[1] + z * basis.u[2];
    const vy = x * basis.v[0] + y * basis.v[1] + z * basis.v[2];
    const depth = x * basis.f[0] + y * basis.f[1] + z * basis.f[2];
    const denom = Math.max(0.45, m.dCam - depth);
    const s = m.dCam / denom;
    return {
      sx: m.cx + ux * s * m.scale,
      sy: m.cy - vy * s * m.scale,
      depth,
      s,
    };
  }

  // Raycast pointer onto the ecliptic plane z = 0
  function pointerToEclipticXY(ev) {
    const m = getViewMetrics();
    const basis = getCameraBasis();
    const px = (ev.clientX - m.rect.left) * m.dpr;
    const py = (ev.clientY - m.rect.top) * m.dpr;
    const Xs = (px - m.cx) / m.scale;
    const Ys = -(py - m.cy) / m.scale;
    const P0 = [
      Xs * basis.u[0] + Ys * basis.v[0],
      Xs * basis.u[1] + Ys * basis.v[1],
      Xs * basis.u[2] + Ys * basis.v[2],
    ];
    const E = [
      m.dCam * basis.f[0],
      m.dCam * basis.f[1],
      m.dCam * basis.f[2],
    ];
    const denom = E[2] - P0[2];
    if (Math.abs(denom) < 1e-4) return null;
    const t = E[2] / denom;
    const x = E[0] + t * (P0[0] - E[0]);
    const y = E[1] + t * (P0[1] - E[1]);
    return { x, y, r: Math.hypot(x, y), px, py };
  }

  function resizeCanvas() {
    const m = getViewMetrics();
    if (canvas.width !== m.W || canvas.height !== m.H) {
      canvas.width = m.W;
      canvas.height = m.H;
    }
    return m;
  }

  function orbitPos(radius, angle, inclRad) {
    const x0 = Math.cos(angle) * radius;
    const y0 = Math.sin(angle) * radius;
    return [x0, y0 * Math.cos(inclRad), y0 * Math.sin(inclRad)];
  }

  function draw(now) {
    const m = resizeCanvas();
    const dt = (now - lastTick) / 1000;
    lastTick = now;

    const d = days[currentIdx] || {};
    const vswNorm = d.vsw != null ? Math.min(2.4, Math.max(0.6, d.vsw / 420)) : 1.0;
    animPhase += dt * vswNorm;

    if (playing && !dragMode && days.length > 1) {
      const prevStep = Math.floor((animPhase - dt * vswNorm) * 14);
      const currStep = Math.floor(animPhase * 14);
      if (currStep !== prevStep) {
        currentIdx = (currentIdx + 1) % days.length;
        updateHud();
      }
    }

    const ctx = canvas.getContext("2d");
    const basis = getCameraBasis();
    ctx.clearRect(0, 0, m.W, m.H);

    // 1. 3D Starfield
    for (const s of stars) {
      const p = project3D(s.x, s.y, s.z, basis, m);
      ctx.fillStyle = `rgba(215, 232, 255, ${s.a})`;
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, s.r * p.s, 0, Math.PI * 2);
      ctx.fill();
    }

    // 2. 3D Ecliptic Reference Grid Rings & Month Markers
    const orbitDefs = [
      { r: 0.39, incl: 7.0 * Math.PI / 180, c: "rgba(175,185,205,0.22)", dash: [3, 5], w: 1 },
      { r: 0.72, incl: 3.39 * Math.PI / 180, c: "rgba(235,195,120,0.24)", dash: [3, 5], w: 1.1 },
      { r: 1.00, incl: 0.0, c: "rgba(96,184,255,0.58)", dash: [], w: 2.2 },
      { r: 1.52, incl: 1.85 * Math.PI / 180, c: "rgba(225,125,95,0.20)", dash: [4, 6], w: 1 },
    ];
    for (const orb of orbitDefs) {
      ctx.save();
      ctx.strokeStyle = orb.c;
      ctx.lineWidth = orb.w;
      ctx.setLineDash(orb.dash);
      ctx.beginPath();
      const segs = 96;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const [wx, wy, wz] = orbitPos(orb.r, a, orb.incl);
        const pt = project3D(wx, wy, wz, basis, m);
        if (i === 0) ctx.moveTo(pt.sx, pt.sy);
        else ctx.lineTo(pt.sx, pt.sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Month labels in 3D ecliptic plane outside 1 AU
    const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
    ctx.font = `${Math.max(10, Math.round(m.W * 0.015))}px 'Author', system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let mo = 0; mo < 12; mo++) {
      const a = -Math.PI / 2 + (mo / 12) * Math.PI * 2;
      const pt = project3D(Math.cos(a) * 1.14, Math.sin(a) * 1.14, 0, basis, m);
      ctx.fillStyle = `rgba(165, 190, 230, ${Math.min(0.95, 0.45 + 0.35 * pt.s)})`;
      ctx.fillText(months[mo], pt.sx, pt.sy);
    }

    // 3. 3D Parker Spiral Solar Wind Arms (with slight 3D heliospheric wave z-oscillation)
    const isStorm = d.dst != null && d.dst <= -50;
    const isAnom = Boolean(d.flagged);
    const windColor = isStorm
      ? "rgba(255, 92, 92, 0.28)"
      : isAnom
      ? "rgba(255, 196, 61, 0.24)"
      : "rgba(110, 200, 255, 0.18)";
    ctx.strokeStyle = windColor;
    ctx.lineWidth = isAnom ? 1.8 : 1.1;
    const nArms = 6;
    for (let k = 0; k < nArms; k++) {
      const baseA = (k / nArms) * Math.PI * 2 + animPhase * 0.45;
      ctx.beginPath();
      for (let step = 0; step <= 28; step++) {
        const frac = step / 28;
        const r = 0.16 + frac * 1.38;
        const a = baseA - frac * (1.3 / vswNorm);
        const zWave = 0.045 * Math.sin(baseA * 2 + frac * 3.0) * frac;
        const pt = project3D(Math.cos(a) * r, Math.sin(a) * r, zWave, basis, m);
        if (step === 0) ctx.moveTo(pt.sx, pt.sy);
        else ctx.lineTo(pt.sx, pt.sy);
      }
      ctx.stroke();
    }

    // 4. 3D Sun-Earth Beam & Optional CME Expanding Shock Shell
    const earthA = angleFromIdx(currentIdx);
    const ex3 = Math.cos(earthA) * 1.0;
    const ey3 = Math.sin(earthA) * 1.0;
    const sunPt = project3D(0, 0, 0, basis, m);
    const earthPt = project3D(ex3, ey3, 0, basis, m);

    const beamGrad = ctx.createLinearGradient(sunPt.sx, sunPt.sy, earthPt.sx, earthPt.sy);
    beamGrad.addColorStop(0, "rgba(255, 200, 70, 0.48)");
    beamGrad.addColorStop(1, isStorm ? "rgba(255, 70, 70, 0.72)" : isAnom ? "rgba(255, 190, 60, 0.55)" : "rgba(80, 195, 255, 0.30)");
    ctx.strokeStyle = beamGrad;
    ctx.lineWidth = isStorm ? 4.2 : isAnom ? 2.8 : 1.7;
    ctx.beginPath();
    ctx.moveTo(sunPt.sx, sunPt.sy);
    ctx.lineTo(earthPt.sx, earthPt.sy);
    ctx.stroke();

    if (isAnom || isStorm) {
      // 3D ICME/Shock arc front approaching Earth along Sun-Earth vector
      ctx.save();
      ctx.strokeStyle = isStorm ? "rgba(255, 85, 85, 0.55)" : "rgba(255, 195, 65, 0.45)";
      ctx.lineWidth = 2.0;
      for (const rFront of [0.84, 0.94]) {
        ctx.beginPath();
        for (let t = -0.35; t <= 0.36; t += 0.05) {
          const a = earthA + t;
          const zArc = Math.sin((t / 0.35) * Math.PI * 0.5) * 0.0;
          const pt = project3D(Math.cos(a) * rFront, Math.sin(a) * rFront, zArc, basis, m);
          if (t === -0.35) ctx.moveTo(pt.sx, pt.sy);
          else ctx.lineTo(pt.sx, pt.sy);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // 5. Collect 3D Drawables and Depth-Sort (back-to-front by depth)
    const drawables = [];

    // Anomaly dots on 1 AU orbit
    for (const ev of events) {
      const ea = angleFromIdx(ev.doy_idx);
      const pt = project3D(Math.cos(ea), Math.sin(ea), 0, basis, m);
      const clr = CLASS_COLORS[ev.cls] || "#8c9bab";
      const rad = (ev.dst != null && ev.dst <= -100 ? 5.0 : ev.dst != null && ev.dst <= -50 ? 4.0 : 2.9) * pt.s;
      drawables.push({
        depth: pt.depth,
        render: () => {
          ctx.fillStyle = clr;
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, rad, 0, Math.PI * 2);
          ctx.fill();
        },
      });
    }

    // Mercury, Venus, Mars with real orbital inclinations
    const planets = [
      { r: 0.39, a: earthA * 4.15 + 0.5, incl: 7.0 * Math.PI / 180, sz: 4.5, c: "#b5b0a8", c2: "#4d4b47", lbl: "Mercury" },
      { r: 0.72, a: earthA * 1.62 + 2.1, incl: 3.39 * Math.PI / 180, sz: 6.5, c: "#f0cc82", c2: "#6b5424", lbl: "Venus" },
      { r: 1.52, a: earthA * 0.53 + 4.0, incl: 1.85 * Math.PI / 180, sz: 5.5, c: "#ea7a58", c2: "#5a2417", lbl: "Mars" },
    ];
    for (const pl of planets) {
      const [wx, wy, wz] = orbitPos(pl.r, pl.a, pl.incl);
      const pt = project3D(wx, wy, wz, basis, m);
      const rPx = pl.sz * pt.s;
      drawables.push({
        depth: pt.depth,
        render: () => {
          const g = ctx.createRadialGradient(pt.sx - rPx * 0.3, pt.sy - rPx * 0.3, rPx * 0.1, pt.sx, pt.sy, rPx);
          g.addColorStop(0, pl.c);
          g.addColorStop(1, pl.c2);
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, rPx, 0, Math.PI * 2);
          ctx.fill();
        },
      });
    }

    // L1 OMNI spacecraft (sunward of Earth)
    const l1Pt = project3D(ex3 * 0.87, ey3 * 0.87, 0, basis, m);
    drawables.push({
      depth: l1Pt.depth,
      render: () => {
        ctx.fillStyle = "#fde047";
        ctx.beginPath();
        ctx.arc(l1Pt.sx, l1Pt.sy, 3.2 * l1Pt.s, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "rgba(253,224,71,0.85)";
        ctx.font = `${Math.max(9, Math.round(m.W * 0.012))}px 'Author', system-ui, sans-serif`;
        ctx.fillText("L1", l1Pt.sx, l1Pt.sy - 8 * l1Pt.s);
      },
    });

    // Sun at (0, 0, 0)
    const sunR = m.scale * 0.135 * sunPt.s;
    drawables.push({
      depth: sunPt.depth,
      render: () => {
        // 3D rotation axis
        const axTop = project3D(0, 0, 0.22, basis, m);
        const axBot = project3D(0, 0, -0.22, basis, m);
        ctx.strokeStyle = "rgba(255, 220, 120, 0.35)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(axTop.sx, axTop.sy);
        ctx.lineTo(axBot.sx, axBot.sy);
        ctx.stroke();

        const sunGlow = ctx.createRadialGradient(sunPt.sx, sunPt.sy, sunR * 0.2, sunPt.sx, sunPt.sy, sunR * 2.5);
        sunGlow.addColorStop(0, "#fff8d6");
        sunGlow.addColorStop(0.35, "#ffb703");
        sunGlow.addColorStop(0.7, "rgba(255, 110, 20, 0.35)");
        sunGlow.addColorStop(1, "rgba(255, 80, 0, 0)");
        ctx.fillStyle = sunGlow;
        ctx.beginPath();
        ctx.arc(sunPt.sx, sunPt.sy, sunR * 2.5, 0, Math.PI * 2);
        ctx.fill();

        const sg = ctx.createRadialGradient(sunPt.sx - sunR * 0.25, sunPt.sy - sunR * 0.25, sunR * 0.1, sunPt.sx, sunPt.sy, sunR);
        sg.addColorStop(0, "#fffbe0");
        sg.addColorStop(0.6, "#ffd166");
        sg.addColorStop(1, "#f77f00");
        ctx.fillStyle = sg;
        ctx.beginPath();
        ctx.arc(sunPt.sx, sunPt.sy, sunR, 0, Math.PI * 2);
        ctx.fill();
      },
    });

    // Earth with 3D sunlit hemisphere, axial tilt, and magnetopause bow shock
    const eRadius = 11.5 * earthPt.s;
    drawables.push({
      depth: earthPt.depth,
      render: () => {
        const haloColor = isStorm
          ? "rgba(255, 77, 79, 0.62)"
          : isAnom
          ? "rgba(250, 173, 20, 0.48)"
          : "rgba(56, 189, 248, 0.38)";
        const earthGlow = ctx.createRadialGradient(earthPt.sx, earthPt.sy, eRadius * 0.4, earthPt.sx, earthPt.sy, eRadius * 2.3);
        earthGlow.addColorStop(0, haloColor);
        earthGlow.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = earthGlow;
        ctx.beginPath();
        ctx.arc(earthPt.sx, earthPt.sy, eRadius * 2.3, 0, Math.PI * 2);
        ctx.fill();

        // 3D Magnetosphere bow-shock ribs facing Sun
        ctx.strokeStyle = isStorm ? "#ff6b6b" : isAnom ? "#ffd166" : "#7dd3fc";
        ctx.lineWidth = 1.4;
        for (const zOff of [-0.04, 0, 0.04]) {
          ctx.beginPath();
          for (let k = -4; k <= 4; k++) {
            const ang = earthA + Math.PI + (k / 4) * 1.15;
            const bx = ex3 + Math.cos(ang) * 0.085;
            const by = ey3 + Math.sin(ang) * 0.085;
            const bp = project3D(bx, by, zOff * Math.cos((k / 4) * 0.9), basis, m);
            if (k === -4) ctx.moveTo(bp.sx, bp.sy);
            else ctx.lineTo(bp.sx, bp.sy);
          }
          ctx.stroke();
        }

        // Earth day/night shading aligned toward Sun
        const sunDirX = sunPt.sx - earthPt.sx;
        const sunDirY = sunPt.sy - earthPt.sy;
        const sunLen = Math.max(1, Math.hypot(sunDirX, sunDirY));
        const lx = (sunDirX / sunLen) * eRadius * 0.45;
        const ly = (sunDirY / sunLen) * eRadius * 0.45;
        const eg = ctx.createRadialGradient(earthPt.sx + lx, earthPt.sy + ly, eRadius * 0.15, earthPt.sx, earthPt.sy, eRadius);
        eg.addColorStop(0, "#7ae2ff");
        eg.addColorStop(0.55, "#1f78d1");
        eg.addColorStop(1, "#071f3d");
        ctx.fillStyle = eg;
        ctx.beginPath();
        ctx.arc(earthPt.sx, earthPt.sy, eRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // Earth 23.4 deg spin axis
        const axA = project3D(ex3 + 0.025, ey3, 0.065, basis, m);
        const axB = project3D(ex3 - 0.025, ey3, -0.065, basis, m);
        ctx.strokeStyle = "rgba(255,255,255,0.65)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(axA.sx, axA.sy);
        ctx.lineTo(axB.sx, axB.sy);
        ctx.stroke();

        ctx.fillStyle = "#ffffff";
        ctx.font = `bold ${Math.max(11, Math.round(m.W * 0.016))}px 'Author', system-ui, sans-serif`;
        ctx.fillText("EARTH", earthPt.sx, earthPt.sy + eRadius + 13);
      },
    });

    // Sort back-to-front (smaller depth first -> larger depth drawn on top)
    drawables.sort((a, b) => a.depth - b.depth);
    for (const item of drawables) {
      item.render();
    }

    rafId = requestAnimationFrame(draw);
  }

  function commitCurrentDate() {
    if (days[currentIdx]) {
      setTriggerValue("picked_date", days[currentIdx].date);
    }
  }

  canvas.onpointerdown = (ev) => {
    const m = getViewMetrics();
    const basis = getCameraBasis();
    const earthA = angleFromIdx(currentIdx);
    const earthPt = project3D(Math.cos(earthA), Math.sin(earthA), 0, basis, m);
    const px = (ev.clientX - m.rect.left) * m.dpr;
    const py = (ev.clientY - m.rect.top) * m.dpr;
    const distEarth = Math.hypot(px - earthPt.sx, py - earthPt.sy);
    const hit = pointerToEclipticXY(ev);

    // Grab Earth if clicking near Earth OR clicking close to the 1 AU orbit ring
    const nearOrbit = hit && Math.abs(hit.r - 1.0) < 0.16;
    if (ev.button === 0 && !ev.shiftKey && (distEarth < 32 * m.dpr || nearOrbit)) {
      dragMode = "earth";
      playing = false;
      playBtn.classList.remove("active");
      playBtn.textContent = "Play Orbit";
      if (hit) {
        currentIdx = idxFromAngle(Math.atan2(hit.y, hit.x));
        updateHud();
      }
    } else {
      dragMode = "camera";
    }
    lastPtrX = ev.clientX;
    lastPtrY = ev.clientY;
    canvas.classList.add("dragging");
    canvas.setPointerCapture(ev.pointerId);
  };

  canvas.onpointermove = (ev) => {
    if (!dragMode) return;
    if (dragMode === "earth") {
      const hit = pointerToEclipticXY(ev);
      if (hit) {
        currentIdx = idxFromAngle(Math.atan2(hit.y, hit.x));
        updateHud();
      }
    } else if (dragMode === "camera") {
      const dx = ev.clientX - lastPtrX;
      const dy = ev.clientY - lastPtrY;
      camState.yaw -= dx * 0.008;
      camState.pitch = Math.max(0.14, Math.min(1.52, camState.pitch + dy * 0.008));
      lastPtrX = ev.clientX;
      lastPtrY = ev.clientY;
    }
  };

  canvas.onpointerup = (ev) => {
    if (!dragMode) return;
    const wasEarth = dragMode === "earth";
    if (wasEarth) {
      const hit = pointerToEclipticXY(ev);
      if (hit) {
        currentIdx = idxFromAngle(Math.atan2(hit.y, hit.x));
        updateHud();
      }
    }
    dragMode = null;
    canvas.classList.remove("dragging");
    if (wasEarth) commitCurrentDate();
  };

  canvas.onwheel = (ev) => {
    ev.preventDefault();
    const factor = ev.deltaY > 0 ? 0.92 : 1.08;
    camState.zoom = Math.max(0.6, Math.min(2.1, camState.zoom * factor));
  };

  resetCamBtn.onclick = () => {
    camState.yaw = -0.68;
    camState.pitch = 0.58;
    camState.zoom = 1.0;
  };

  yearSel.onchange = () => {
    setTriggerValue("picked_year", Number(yearSel.value));
  };

  playBtn.onclick = () => {
    playing = !playing;
    playBtn.classList.toggle("active", playing);
    playBtn.textContent = playing ? "Pause" : "Play Orbit";
    if (!playing) commitCurrentDate();
  };

  presetBtns.forEach((btn) => {
    btn.onclick = () => {
      const target = btn.getAttribute("data-jump");
      if (target) setTriggerValue("picked_date", target);
    };
  });

  updateHud();
  rafId = requestAnimationFrame(draw);

  return () => {
    cancelAnimationFrame(rafId);
  };
}
"""

_SOLAR_SYSTEM_COMPONENT = st.components.v2.component(
    "helios_solar_system_explorer",
    html=SOLAR_SYSTEM_HTML,
    css=SOLAR_SYSTEM_CSS,
    js=SOLAR_SYSTEM_JS,
)


def render_solar_system_explorer(
    payload: dict,
    key: str = "solar_system_orbit",
):
    """Mount the interactive 3D Solar System orbit explorer and return its trigger state."""
    return _SOLAR_SYSTEM_COMPONENT(
        data=payload,
        key=key,
        on_picked_date_change=lambda: None,
        on_picked_year_change=lambda: None,
    )
