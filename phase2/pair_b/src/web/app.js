/* Inside Camera 156 · Phase 2 Pair B White-Box Explorer (Option B) */
(() => {
  "use strict";

  const DATA_URL = "/results/camera156_whitebox.json";

  const state = {
    data: null,
    cohort: "all",       // "all" | "night" | "day"
    mode: "baseline",    // "baseline" | "cover_bar" | "zero_r13" | "zero_r12_13" | "zero_r6_7"
    knnBackbone: "ft",   // "ft" | "frozen"
    knnScope: "pred",     // "pred" (ExMatchina predicted class) | "all" (unfiltered)
    frameIdx: 0,
    prevAllFrameIdx: 0,
  };

  const $ = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function fmtPct(v, dec = 1) {
    return `${Number(v).toFixed(dec)}%`;
  }

  function fmtSigned(v, dec = 2) {
    const n = Number(v);
    return `${n >= 0 ? "+" : "−"}${Math.abs(n).toFixed(dec)}`;
  }

  function fmtSpeciesLabel(common, sci) {
    if (!sci || common.toLowerCase() === sci.toLowerCase()) return common;
    return `${common} (${sci})`;
  }

  // Tooltip helpers
  const tooltip = $("tooltip");

  function showTooltip(ev, html) {
    tooltip.innerHTML = html;
    tooltip.style.display = "block";
    moveTooltip(ev);
  }

  function moveTooltip(ev) {
    if (tooltip.style.display !== "block") return;
    const pad = 12;
    const rect = tooltip.getBoundingClientRect();
    let x = ev.clientX + pad;
    let y = ev.clientY + pad;
    if (x + rect.width > window.innerWidth - 8) x = ev.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8) y = ev.clientY - rect.height - pad;
    tooltip.style.left = `${Math.max(6, x)}px`;
    tooltip.style.top = `${Math.max(6, y)}px`;
  }

  function hideTooltip() {
    tooltip.style.display = "none";
  }

  // Exact object-fit:contain bounding box placement measured from actual rendered img rect
  function placeBbox(boxEl, imgEl, bbox) {
    if (!boxEl || !imgEl || !Array.isArray(bbox) || bbox.length !== 4) {
      if (boxEl) boxEl.style.display = "none";
      return;
    }
    const parent = boxEl.parentElement;
    const nw = imgEl.naturalWidth;
    const nh = imgEl.naturalHeight;
    if (!parent || !nw || !nh) {
      boxEl.style.display = "none";
      return;
    }
    const pRect = parent.getBoundingClientRect();
    const iRect = imgEl.getBoundingClientRect();
    if (!iRect.width || !iRect.height) return;
    const scale = Math.min(iRect.width / nw, iRect.height / nh);
    const rw = nw * scale;
    const rh = nh * scale;
    const ox = (iRect.left - pRect.left - parent.clientLeft) + (iRect.width - rw) / 2;
    const oy = (iRect.top - pRect.top - parent.clientTop) + (iRect.height - rh) / 2;
    const [x0, y0, x1, y1] = bbox;
    boxEl.style.left = `${ox + x0 * rw}px`;
    boxEl.style.top = `${oy + y0 * rh}px`;
    boxEl.style.width = `${Math.max(4, (x1 - x0) * rw)}px`;
    boxEl.style.height = `${Math.max(4, (y1 - y0) * rh)}px`;
    boxEl.style.display = "block";
  }

  let activeDialogBbox = null;

  // Click-to-zoom dialog (clears prior src immediately to prevent stale-frame flash)
  const imageDialog = $("imageDialog");
  $("dialogClose").addEventListener("click", () => imageDialog.close());
  imageDialog.addEventListener("click", (ev) => {
    if (ev.target === imageDialog) imageDialog.close();
  });
  imageDialog.addEventListener("close", () => {
    activeDialogBbox = null;
    $("dialogBbox").style.display = "none";
  });

  function openZoom(title, imgUrl, caption, bbox = null) {
    const img = $("dialogImg");
    const box = $("dialogBbox");
    activeDialogBbox = bbox;
    box.style.display = "none";
    const syncDialogBox = () => {
      if (!imageDialog.open) return;
      requestAnimationFrame(() => {
        if (imageDialog.open) placeBbox(box, img, activeDialogBbox);
      });
    };
    img.onload = syncDialogBox;
    img.removeAttribute("src");
    $("dialogTitle").textContent = title;
    $("dialogCaption").textContent = caption;
    imageDialog.showModal();
    img.src = imgUrl;
    if (img.complete && img.naturalWidth) syncDialogBox();
  }

  function syncSpatialSquare() {
    const pair = $("spatialPair");
    const side = Math.max(0, Math.floor(Math.min(pair.clientWidth, pair.clientHeight) - 2));
    const box = $("photoBox");
    box.style.width = box.style.height = `${side}px`;
  }

  function renderFooterExample(data, cohort, animal) {
    const example = data.frames.find((frame) => !frame.is_real_animal
      && (cohort === "all" || frame.lighting === cohort)
      && frame.maps.target_common.toLowerCase() === animal.toLowerCase());
    const ctx = $("layerExample").getContext("2d");
    ctx.clearRect(0, 0, 14, 14);
    if (example) drawDivergingGrid(ctx, example.maps.l49_contrastive, 14, true);
  }

  // =========================================================================
  // COLUMN 1: CONTRASTIVE GRAD-CAM ATTRIBUTION BY LAYER
  // =========================================================================
  function renderCol1() {
    const { data, cohort } = state;
    const { stages, objective_label: objective } = data.layer_trajectories[cohort];
    const animal = objective.split(" − ")[0];
    renderFooterExample(data, cohort, animal);
    $("layerObjective").textContent = `Contrastive Grad-CAM · ${objective.replace(" − ", " vs. ")}`;

    const svg = $("layerChart");
    const W = svg.clientWidth;
    const H = svg.clientHeight;
    if (W < 150 || H < 100) return;
    const first = stages[0];
    const last = stages.at(-1);
    svg.replaceChildren();
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("aria-label",
      `Footer heat share across five layers. Divide the pooled positive ${objective} Grad-CAM heat in the footer band by all pooled positive heat. ` +
      `At layer ${last.depth}, ${fmtPct(last.ft_ctr_pct)} for the fine-tuned model and ` +
      `${fmtPct(last.frozen_ctr_pct)} for the frozen ImageNet control on the same frames.`);

    const left = 40;
    const right = W - 13;
    const top = 13;
    const bottom = H - 42;
    const xAt = (depth) => left + 8 + (right - left - 16) * (depth - first.depth) / (last.depth - first.depth);
    const yAt = (pct) => bottom - (bottom - top) * pct / 100;

    const late = stages.at(-2);
    const lateX = xAt(late.depth) - 10;
    el("rect", { x: lateX, y: top, width: right - lateX, height: bottom - top, fill: "#fcf6e9" }, svg);

    for (const tick of [0, 25, 50, 75, 100]) {
      const y = yAt(tick);
      el("line", {
        x1: left, y1: y, x2: right, y2: y,
        stroke: tick === 0 ? "#97a3ae" : "#e3e7ec",
      }, svg);
      el("text", {
        x: left - 7, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#4d5965",
      }, svg).textContent = `${tick}%`;
    }

    const series = [
      { key: "ctrl_ctr_pct", stroke: "var(--other-line)", fill: "var(--other-line)", dash: "1 5", width: 2, radius: 2.8, marker: "diamond" },
      { key: "frozen_ctr_pct", stroke: "var(--frozen-line)", fill: "white", dash: "8 4", width: 2.2, radius: 3.4, marker: "square" },
      { key: "ft_ctr_pct", stroke: "var(--model)", fill: "var(--model-fill)", width: 2.8, radius: 4.5, marker: "circle" },
    ];
    for (const { key, stroke, fill, dash, width, radius, marker } of series) {
      const points = stages.map((s) => `${xAt(s.depth)},${yAt(s[key])}`).join(" ");
      el("polyline", {
        points, fill: "none", stroke, "stroke-width": width,
        "stroke-dasharray": dash, "stroke-linecap": "round", "stroke-linejoin": "round",
      }, svg);
      for (const stage of stages) {
        const x = xAt(stage.depth);
        const y = yAt(stage[key]);
        const style = { fill, stroke, "stroke-width": 1.5 };
        if (marker === "circle") {
          el("circle", { cx: x, cy: y, r: radius, ...style }, svg);
        } else {
          el("rect", {
            x: x - radius, y: y - radius, width: 2 * radius, height: 2 * radius,
            transform: marker === "diamond" ? `rotate(45 ${x} ${y})` : null,
            ...style,
          }, svg);
        }
      }
    }

    const guide = el("line", {
      y1: top, y2: bottom, stroke: "#455364", "stroke-dasharray": "3 3", opacity: 0,
    }, svg);
    const labelStyle = "paint-order:stroke;stroke:white;stroke-width:4px;stroke-linejoin:round;";
    el("text", {
      x: (left + right) / 2, y: H - 5, "text-anchor": "middle",
      "font-size": 11.5, fill: "#4d5965",
    }, svg).textContent = "ResNet-50 layer (early → late)";

    stages.forEach((stage, i) => {
      const x = xAt(stage.depth);
      const isLate = stage.depth >= late.depth;
      const isLast = stage === last;
      el("line", { x1: x, x2: x, y1: bottom, y2: bottom + 5, stroke: "#97a3ae" }, svg);
      el("text", {
        x, y: bottom + 20, "text-anchor": "middle", "font-size": 11.5,
        "font-weight": isLate ? 700 : 400, fill: "#374151",
      }, svg).textContent = stage.depth;

      if (i === 0 || isLate) {
        el("text", {
          x: isLast ? x + 3 : x, y: yAt(stage.ft_ctr_pct) - 12,
          "text-anchor": isLast ? "end" : "middle", "font-size": isLast ? 17 : 12,
          "font-weight": 700, fill: "#806000", style: labelStyle,
        }, svg).textContent = fmtPct(stage.ft_ctr_pct);
      }
      if (isLast) {
        el("text", {
          x: x + 3, y: yAt(stage.frozen_ctr_pct) - 10, "text-anchor": "end",
          "font-size": 11.5, "font-weight": 700, fill: "var(--frozen-line)", style: labelStyle,
        }, svg).textContent = fmtPct(stage.frozen_ctr_pct);
      }

      const hitLeft = i === 0 ? left : (x + xAt(stages[i - 1].depth)) / 2;
      const hitRight = isLast ? right : (x + xAt(stages[i + 1].depth)) / 2;
      const hit = el("rect", {
        x: hitLeft, y: top, width: hitRight - hitLeft, height: bottom - top,
        fill: "transparent", style: "cursor:help;",
      }, svg);
      hit.addEventListener("mouseenter", (ev) => {
        guide.setAttribute("x1", x);
        guide.setAttribute("x2", x);
        guide.setAttribute("opacity", "0.45");
        const lastLayerDetail = isLast
          ? `<div class="tt-sep"></div>
             <b>Fine-tuned, bottom row alone:</b> ${fmtPct(stage.ft_ctr_r13_pct)}<br>
             <b>Fine-tuned, bottom three rows:</b> ${fmtPct(stage.ft_ctr_r11_13_pct)}<br>
             <b>Frozen, bottom row alone:</b> ${fmtPct(stage.frozen_ctr_r13_pct)}`
          : "";
        showTooltip(ev, `
          <b>${stage.label} · ${stage.grid}×${stage.grid} grid</b><br>
          ${stage.rows_label} cover ${fmtPct(stage.uniform_pct)} of the grid.<br>
          <div class="tt-sep"></div>
          C156 fine-tuned: <b class="ink-model">${fmtPct(stage.ft_ctr_pct)}</b><br>
          C156 frozen ImageNet: <b>${fmtPct(stage.frozen_ctr_pct)}</b><br>
          Other empty cameras (${data.meta.n_other_test_empty_cams}): <b>${fmtPct(stage.ctrl_ctr_pct)}</b>
          ${lastLayerDetail}
          <div class="tt-sep"></div>
          Standard ReLU Grad-CAM clipped: <b>${fmtPct(stage.ft_std_clip_pct)}</b><br>
          Bar L2 energy (fine-tuned vs. frozen): <b>${fmtPct(stage.ft_l2_bar_pct)}</b> vs. ${fmtPct(stage.frozen_l2_bar_pct)}<br>
          Global linear CKA: <b>${stage.cka_vs_frozen.toFixed(3)}</b>
        `);
      });
      hit.addEventListener("mousemove", moveTooltip);
      hit.addEventListener("mouseleave", () => {
        guide.setAttribute("opacity", "0");
        hideTooltip();
      });
    });
  }

  // =========================================================================
  // COLUMN 2: HEATMAP AND FOOTER COVER
  // =========================================================================
  function drawHeatmap(frame) {
    const canvas = $("heatCanvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, 448, 448);

    const r12Guide = $("r12Guide");
    r12Guide.style.display = "none";

    const maps = frame.maps;
    const shortTarget = maps.target_common === "Brazilian rabbit"
      ? "rabbit"
      : (maps.target_common === "Lowland paca" ? "paca" : maps.target_common.toLowerCase());
    $("ctrPosLbl").textContent = `favors ${shortTarget}`;

    const ctrLegend = $("ctrLegend");
    if (state.mode === "cover_bar") {
      ctrLegend.style.opacity = "0.45";
      $("mapNote").textContent = "";
      return;
    }

    ctrLegend.style.opacity = "1";
    const l49Active = state.mode === "zero_r13" || state.mode === "zero_r12_13" || state.mode === "zero_r6_7";
    drawDivergingGrid(ctx, maps.l49_contrastive, 14);
    r12Guide.style.display = "block";
    $("mapNote").textContent = l49Active ? "Heatmap before row removal" : "";
  }

  function drawDivergingGrid(ctx, gridFloat, sz, amberOnly = false) {
    let maxPos = 1e-6;
    let maxNeg = 1e-6;
    for (let r = 0; r < sz; r++) {
      for (let c = 0; c < sz; c++) {
        const v = gridFloat[r][c];
        if (v > maxPos) maxPos = v;
        if (-v > maxNeg) maxNeg = -v;
      }
    }
    const off = document.createElement("canvas");
    off.width = sz;
    off.height = sz;
    const octx = off.getContext("2d");
    const imgData = octx.createImageData(sz, sz);
    const d = imgData.data;
    for (let r = 0; r < sz; r++) {
      for (let c = 0; c < sz; c++) {
        const raw = gridFloat[r][c];
        const idx = (r * sz + c) * 4;
        if (raw > 0) {
          const norm = Math.min(1, raw / maxPos);
          if (!amberOnly && norm < 0.08) {
            d[idx + 3] = 0;
          } else {
            d[idx] = Math.round(238 - norm * 28);
            d[idx + 1] = Math.round(186 - norm * 56);
            d[idx + 2] = Math.round(48 - norm * 38);
            d[idx + 3] = Math.round(Math.pow(norm, 0.72) * 224);
          }
        } else if (!amberOnly) {
          const norm = Math.min(1, -raw / maxNeg);
          if (norm < 0.12) {
            d[idx + 3] = 0;
          } else {
            d[idx] = 0;
            d[idx + 1] = 74;
            d[idx + 2] = 152;
            d[idx + 3] = Math.round(Math.pow(norm, 0.75) * 165);
          }
        }
      }
    }
    octx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, ctx.canvas.width, ctx.canvas.height);
  }

  function renderCol2() {
    const { data, cohort, mode, frameIdx } = state;
    const frame = data.frames[frameIdx];
    const isCover = mode === "cover_bar";

    const cover = $("coverBarBtn");
    cover.setAttribute("aria-pressed", String(isCover));
    cover.textContent = isCover ? "Show original" : "Cover footer";

    const imgUrl = `/images/${encodeURIComponent(frame.filename)}?mode=model${isCover ? "&mask_bar=1" : ""}`;
    const imgEl = $("mainPhoto");
    if (imgEl.dataset.curUrl !== imgUrl) {
      imgEl.src = imgUrl;
      imgEl.dataset.curUrl = imgUrl;
    }
    $("photoBadge").textContent = `Camera 156 · ${frame.label}`;

    drawHeatmap(frame);

    const fState = frame.states[mode];
    const pill = $("framePredPill");
    pill.textContent = `${fState.pred_common} (${Math.round(fState.prob_pct)}%)`;
    pill.className = "pred-pill " + (fState.is_halluc ? "halluc" : (fState.is_empty ? "ok" : "neutral"));
    pill.title = `Logits — empty: ${fmtSigned(fState.z_empty)}, Brazilian rabbit: ${fmtSigned(fState.z_rabbit)}, lowland paca: ${fmtSigned(fState.z_paca)}`;
    $("frameGtText").textContent = `Label: ${frame.gt_common}`;
    $("frameGtText").title = `Ground truth label: ${fmtSpeciesLabel(frame.gt_common, frame.gt_sci)}`;

    const strips = data.strips[cohort];
    const footer = strips.find((strip) => strip.is_bar);
    $("coverResult").textContent = `Covering the footer raised the “empty” score by ${footer.dz0_black.toFixed(1)} on average, the largest rise across ${strips.length} equal strips.`;
  }

  // =========================================================================
  // COLUMN 3: EXACT 14-ROW ADDITIVE LOGIT PROFILE & SPATIALLY LOCAL FIX
  // =========================================================================
  function renderCol3() {
    const { data, cohort, mode } = state;
    const rows = data.layer49_rows[cohort];
    const intObj = data.interventions[mode];
    const cohData = intObj.cohorts[cohort];
    const ctrl = intObj.controls;
    const baseCoh = data.interventions.baseline.cohorts[cohort];
    const baseCtrl = data.interventions.baseline.controls;
    const meta = data.meta;

    $("intPills").querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
    });
    $("coverBanner").classList.toggle("visible", mode === "cover_bar");
    const activeMeta = data.interventions_meta.find((m) => m.id === mode);
    $("col3ModeTag").textContent = activeMeta ? activeMeta.label : "";

    const zeroSet = new Set(activeMeta && Array.isArray(activeMeta.zero_rows) ? activeMeta.zero_rows : []);
    const clickableRows = new Set([6, 7, 12, 13]);

    const svg = $("rowChart");
    svg.innerHTML = "";
    const W = Math.max(150, svg.clientWidth);
    const H = Math.max(100, svg.clientHeight);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const m = { t: 16, r: 44, b: 22, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const rowH = ph / 14;
    const barH = Math.min(17, rowH * 0.64);

    const minV = -5.6;
    const maxV = 0.7;
    const xAt = (v) => m.l + ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * pw;
    const x0 = xAt(0);

    const axHdr = el("text", { x: xAt(-2.8), y: 11, "text-anchor": "middle", "font-size": 10, fill: "#666" }, svg);
    axHdr.textContent = "← lowers the “empty” score";

    for (const tk of [-5, -4, -3, -2, -1, 0]) {
      const x = xAt(tk);
      el("line", {
        x1: x, y1: m.t, x2: x, y2: m.t + ph,
        stroke: tk === 0 ? "#999" : "#eeeeee",
        "stroke-width": tk === 0 ? 1.1 : 1,
      }, svg);
      const t = el("text", {
        x, y: m.t + ph + 14, "text-anchor": "middle",
        "font-size": 10, fill: "#666",
      }, svg);
      t.textContent = tk === 0 ? "0" : `−${Math.abs(tk)}`;
    }

    rows.forEach((r, idx) => {
      const y = m.t + idx * rowH;
      const isZeroed = zeroSet.has(r.row);
      const isHot = r.row >= 11;
      const isClickable = clickableRows.has(r.row);

      if (isZeroed) {
        el("rect", {
          x: m.l, y: y + 0.5, width: pw + 36, height: rowH - 1,
          fill: mode === "zero_r6_7" ? "#fbf3db" : "#e1eef7",
          opacity: 0.75,
        }, svg);
      }

      const rLbl = el("text", {
        x: m.l - 6, y: y + rowH / 2 + 4, "text-anchor": "end",
        "font-size": 10.5,
        "font-weight": (isHot || isZeroed) ? "700" : "400",
        fill: isZeroed ? (mode === "zero_r6_7" ? "#806000" : "#004488") : (isHot ? "#806000" : "#666"),
      }, svg);
      rLbl.textContent = `Row ${r.row}`;

      const xv = xAt(r.z_empty);
      const bx = Math.min(x0, xv);
      const bw = Math.max(1.5, Math.abs(xv - x0));
      el("rect", {
        x: bx, y: y + (rowH - barH) / 2, width: bw, height: barH,
        fill: isZeroed ? "none" : (isHot ? "#DDAA33" : "#5c7fa6"),
        stroke: isZeroed ? (mode === "zero_r6_7" ? "#806000" : "#004488") : (isHot ? "#806000" : "none"),
        "stroke-width": isZeroed ? 1.3 : (isHot ? 0.8 : 0),
        "stroke-dasharray": isZeroed ? "3,2" : null,
      }, svg);

      if (isZeroed) {
        const zt = el("text", {
          x: x0 + 6, y: y + rowH / 2 + 4, "font-size": 10, "font-weight": "700",
          fill: mode === "zero_r6_7" ? "#806000" : "#004488",
        }, svg);
        zt.textContent = "×0";
      } else if (isHot) {
        const vt = el("text", {
          x: bx - 4, y: y + rowH / 2 + 4, "text-anchor": "end",
          "font-size": 10, "font-weight": "700", fill: "#806000",
        }, svg);
        vt.textContent = fmtSigned(r.z_empty, 1);
      }

      const hit = el("rect", {
        x: 0, y, width: W, height: rowH, fill: "transparent",
        style: isClickable ? "cursor:pointer;" : "cursor:default;",
      }, svg);
      hit.addEventListener("mouseenter", (ev) => {
        hit.setAttribute("fill", "rgba(0, 68, 136, 0.08)");
        let clickTip = "";
        if (r.row === 13) clickTip = "<br><i>Click to toggle Zero row 13</i>";
        else if (r.row === 12) clickTip = "<br><i>Click to toggle Zero rows 12–13</i>";
        else if (r.row === 6 || r.row === 7) clickTip = "<br><i>Click to toggle Control rows 6–7</i>";
        showTooltip(ev, `
          <b>Layer 49 · Row ${r.row}</b> (nominal y = ${r.y0}–${r.y1} px)<br>
          Exact additive empty logit: <b class="${isHot ? "ink-model" : "ink-train"}">${fmtSigned(r.z_empty)}</b><br>
          Rabbit − empty margin: <b>${fmtSigned(r.margin_rabbit)}</b> · Paca − empty: <b>${fmtSigned(r.margin_paca)}</b><br>
          Activation norm ‖A₄‖: <b>${r.norm_c156.toFixed(1)}</b> (${r.norm_ratio.toFixed(2)}× normal empty)<br>
          Zeroing Row ${r.row} alone → <b>${fmtPct(r.zero_single_empty_pct)}</b> empty
          ${clickTip}
        `);
      });
      hit.addEventListener("mousemove", moveTooltip);
      hit.addEventListener("mouseleave", () => {
        hit.setAttribute("fill", "transparent");
        hideTooltip();
      });
      if (isClickable) {
        hit.addEventListener("click", () => {
          if (r.row === 13) setMode(state.mode === "zero_r13" ? "baseline" : "zero_r13");
          else if (r.row === 12) setMode(state.mode === "zero_r12_13" ? "baseline" : "zero_r12_13");
          else if (r.row === 6 || r.row === 7) setMode(state.mode === "zero_r6_7" ? "baseline" : "zero_r6_7");
        });
      }
    });

    // 2 Clean, Consistent Impact Metric Rows (both higher = better!)
    const c156Lbls = {
      all: `Camera 156 empty (${cohData.n})`,
      night: `Camera 156 Night IR empty (${cohData.n})`,
      day: `Camera 156 Day RGB empty (${cohData.n})`,
    };
    $("metricC156Lbl").textContent = c156Lbls[cohort];
    $("metricOtherLbl").textContent = `Other ${ctrl.other_ani_cams} test cameras (${ctrl.other_ani_n} animals)`;

    const m1Val = $("metricC156Val");
    m1Val.textContent = `${fmtPct(cohData.empty_pct)} empty`;
    m1Val.className = "metric-val " + (cohData.empty_pct >= 80 ? "ink-train" : "ink-model");
    $("metricC156Bar").style.width = `${cohData.empty_pct}%`;
    $("metricC156Bar").style.background = cohData.empty_pct >= 80 ? "#004488" : "#DDAA33";

    const dpp = ctrl.other_ani_delta_pp;
    const deltaStr = mode === "baseline" ? "" : ` (${dpp >= 0 ? "+" : "−"}${Math.abs(dpp).toFixed(1)} pp)`;
    const m3Val = $("metricOtherVal");
    m3Val.textContent = `${fmtPct(ctrl.other_ani_acc_pct)}${deltaStr}`;
    m3Val.className = "metric-val";
    $("metricOtherBar").style.width = `${ctrl.other_ani_acc_pct}%`;
    $("metricOtherBar").style.background = "#5c7fa6";

    const bindTip = (id, htmlFn) => {
      const node = $(id);
      node.onmouseenter = (ev) => showTooltip(ev, htmlFn());
      node.onmousemove = moveTooltip;
      node.onmouseleave = hideTooltip;
    };

    const isRowAblation = mode === "zero_r13" || mode === "zero_r12_13" || mode === "zero_r6_7";
    bindTip("metricC156", () => {
      const frozen = data.frozen_baseline.cohorts[cohort];
      const avgplNote = isRowAblation
        ? `<div class="tt-sep"></div>Exact avgpool parity: <b>${fmtPct(cohData.avgpl_empty_pct)}</b> empty (z_empty = ${fmtSigned(cohData.avgpl_z_empty)}) — identical argmax because max |fc bias| = ${meta.fc_bias_max_abs.toFixed(3)}.`
        : "";
      return `
        <b>${c156Lbls[cohort]} · ${activeMeta.label}</b><br>
        Empty: <b class="ink-train">${fmtPct(cohData.empty_pct)}</b> (baseline ${fmtPct(baseCoh.empty_pct)})<br>
        Brazilian rabbit: <b>${fmtPct(cohData.rabbit_pct)}</b> · Lowland paca: <b>${fmtPct(cohData.paca_pct)}</b><br>
        Mean logits: z_empty = <b>${fmtSigned(cohData.z_empty)}</b>, z_rabbit = ${fmtSigned(cohData.z_rabbit)}, z_paca = ${fmtSigned(cohData.z_paca)}
        <div class="tt-sep"></div>
        Frozen ImageNet control: <b>${fmtPct(frozen.empty_pct)}</b> empty · <b>${fmtPct(frozen.rabbit_pct + frozen.paca_pct, 0)}</b> rabbit/paca
        ${avgplNote}
      `;
    });

    bindTip("metricOther", () => `
      <b>Unseen test control (${ctrl.other_ani_n} real animals · ${ctrl.other_ani_cams} cameras)</b><br>
      Top-1 species accuracy: <b>${fmtPct(ctrl.other_ani_acc_pct)}</b> (${dpp >= 0 ? "+" : "−"}${Math.abs(dpp).toFixed(1)} pp vs baseline)<br>
      Frames lost / gained vs baseline: <b>${ctrl.other_ani_lost}</b> lost, <b>${ctrl.other_ani_gained}</b> gained<br>
      Other ${meta.n_other_test_empty} empty frames (${meta.n_other_test_empty_cams} cams): <b>${fmtPct(ctrl.other_emp_acc_pct)}</b> empty (baseline ${fmtPct(baseCtrl.other_emp_acc_pct)})<br>
      Camera 156 real animals (${ctrl.c156_ani_n}): <b>${ctrl.c156_ani_rab_paca}/${ctrl.c156_ani_n}</b> rabbit/paca hallucinations (baseline ${baseCtrl.c156_ani_rab_paca}/${baseCtrl.c156_ani_n})
    `);
  }

  // =========================================================================
  // BOTTOM STRIP: FULL 129,809-TRAIN NEAREST NEIGHBORS (LIVE WITH COL 2 & 3!)
  // =========================================================================
  function renderBottomStrip() {
    const { data, mode, knnBackbone, knnScope, frameIdx } = state;
    const isFrozen = knnBackbone === "frozen";
    const isPredScope = knnScope === "pred";
    const frame = data.frames[frameIdx];

    $("knnBackboneSeg").querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.bb === knnBackbone));
    });
    $("knnScopeSeg").querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.scope === knnScope));
    });

    const matchState = frame.states[isFrozen ? "frozen" : mode];
    $("knnLabel").textContent = isPredScope ? matchState.pred_common : "All classes";
    $("knnFilterHelp").textContent = isPredScope
      ? "The model’s prediction for this photo sets the label filter."
      : "Training photos with any dataset label can appear.";
    $("knnQuery").textContent = `${frame.label} · Ranked by similarity in the last layer`;


    // 5 Neighbor Photo Tiles for selected Camera 156 frame
    // Use native 4:3 URL (cached 1 hr by server) -> minimal pillarboxing & full bottom white bar visible!
    const neighbors = isPredScope
      ? matchState.neighbors_pred
      : matchState.neighbors;
    const container = $("neighborTiles");
    container.innerHTML = "";

    neighbors.forEach((nb, rank) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ntile";

      const trackCls = nb.is_sa_wb
        ? "sa-wb"
        : (nb.is_cam0
            ? "cam0-wb"
            : ((nb.is_empty && !nb.has_white_bar) ? "norm-emp" : "other-cam"));
      const imgUrl = `/images/${encodeURIComponent(nb.filename)}`;

      btn.innerHTML = `
        <div class="ntile-photo">
          <img src="${imgUrl}" alt="${nb.camera_name} · ${nb.species_common}">
          <div class="animal-bbox"></div>
          <span class="ntile-rank">#${rank + 1}</span>
        </div>
        <div class="ntile-track ${trackCls}">
          <span>${nb.camera_name} · ${nb.species_common}</span>
        </div>
      `;

      const imgEl = btn.querySelector(".ntile-photo img");
      const boxEl = btn.querySelector(".animal-bbox");
      if (nb.bbox) {
        boxEl._bbox = nb.bbox;
        boxEl._img = imgEl;
        imgEl.addEventListener("load", () => placeBbox(boxEl, imgEl, nb.bbox));
        if (imgEl.complete && imgEl.naturalWidth) {
          requestAnimationFrame(() => placeBbox(boxEl, imgEl, nb.bbox));
        }
      }

      const spFull = fmtSpeciesLabel(nb.species_common, nb.species_sci);
      btn.addEventListener("mouseenter", (ev) => {
        showTooltip(ev, `
          <b>#${rank + 1} Nearest train frame · ${nb.camera_name}</b><br>
          Label: <b>${spFull}</b><br>
          Cosine similarity: <b>${nb.cos_sim.toFixed(3)}</b><br>
          ${nb.camera_name} training empty rate: <b>${fmtPct(nb.cam_empty_pct, 1)}</b><br>
          Bottom 24 px white bar: <b>${nb.has_white_bar ? "Yes (matches Camera 156)" : "No"}</b>
          <div class="tt-sep"></div>
          <i>Click photo to zoom full resolution</i>
        `);
      });
      btn.addEventListener("mousemove", moveTooltip);
      btn.addEventListener("mouseleave", hideTooltip);
      btn.addEventListener("click", () => {
        hideTooltip();
        openZoom(
          `#${rank + 1} Neighbor · ${nb.camera_name} (${nb.species_common})`,
          imgUrl,
          `${nb.camera_name} (train split) · Label: ${spFull} · Cosine similarity: ${nb.cos_sim.toFixed(3)} · ${nb.camera_name} empty rate: ${fmtPct(nb.cam_empty_pct, 1)} · ${nb.has_white_bar ? "Has 24 px bottom white bar" : "No white bar"}.`,
          nb.bbox || null
        );
      });
      container.appendChild(btn);
    });
  }

  // =========================================================================
  // STATE CONTROLLERS & EVENT BINDING
  // =========================================================================
  function setCohort(next) {
    if (state.cohort === next) return;
    const prev = state.cohort;
    if (prev === "all") state.prevAllFrameIdx = state.frameIdx;
    state.cohort = next;
    $("cohortSeg").querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.cohort === next));
    });

    if (next === "all") {
      state.frameIdx = state.prevAllFrameIdx;
      $("frameSelect").value = String(state.frameIdx);
    } else {
      const cur = state.data.frames[state.frameIdx];
      if (cur.lighting !== next) {
        const matchIdx = state.data.frames.findIndex((f) => f.lighting === next && !f.is_real_animal);
        if (matchIdx >= 0) {
          state.frameIdx = matchIdx;
          $("frameSelect").value = String(matchIdx);
        }
      }
    }
    renderAll();
  }

  function setMode(next) {
    state.mode = next;
    state.knnBackbone = "ft";
    renderAll();
  }

  function renderAll() {
    renderCol1();
    renderCol2();
    renderCol3();
    renderBottomStrip();
  }

  function wireControls() {
    const meta = state.data.meta;
    $("topbarSub").textContent = `White-box diagnosis on ${fmtInt(meta.n_empty_all)} empty test frames · Fine-Tuned vs. Frozen ImageNet control`;
    $("btnCohAll").textContent = `All (${meta.n_empty_all})`;
    $("btnCohNight").textContent = `Night IR (${meta.n_empty_night})`;
    $("btnCohDay").textContent = `Day RGB (${meta.n_empty_day})`;

    $("cohortSeg").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-cohort]");
      if (btn) setCohort(btn.dataset.cohort);
    });

    $("coverBarBtn").addEventListener("click", () => {
      setMode(state.mode === "cover_bar" ? "baseline" : "cover_bar");
    });

    $("clearCoverBtn").addEventListener("click", () => {
      setMode("baseline");
    });

    $("intPills").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-mode]");
      if (btn) setMode(btn.dataset.mode);
    });

    $("knnBackboneSeg").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-bb]");
      if (!btn) return;
      state.knnBackbone = btn.dataset.bb;
      renderBottomStrip();
    });

    $("knnScopeSeg").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-scope]");
      if (!btn) return;
      state.knnScope = btn.dataset.scope;
      renderBottomStrip();
    });

    const sel = $("frameSelect");
    state.data.frames.forEach((fr, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = fr.label;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", () => {
      state.frameIdx = Number(sel.value);
      if (state.cohort === "all") state.prevAllFrameIdx = state.frameIdx;
      renderCol2();
      renderBottomStrip();
    });

    const openMainZoom = () => {
      const fr = state.data.frames[state.frameIdx];
      const fState = fr.states[state.mode];
      const isCover = state.mode === "cover_bar";
      const url = isCover
        ? `/images/${encodeURIComponent(fr.filename)}?mode=model&mask_bar=1`
        : `/images/${encodeURIComponent(fr.filename)}`;
      const activeMeta = state.data.interventions_meta.find((m) => m.id === state.mode);
      openZoom(
        `Camera 156 · ${fr.label} (${activeMeta.label})`,
        url,
        `Ground truth: ${fmtSpeciesLabel(fr.gt_common, fr.gt_sci)} · Active prediction (${activeMeta.label}): ${fState.pred_common} (${Math.round(fState.prob_pct)}%) · Logits — empty: ${fmtSigned(fState.z_empty)}, Brazilian rabbit: ${fmtSigned(fState.z_rabbit)}, lowland paca: ${fmtSigned(fState.z_paca)}.`
      );
    };
    $("photoBox").addEventListener("click", openMainZoom);
    $("photoBox").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openMainZoom();
      }
    });

    // Keep the photo square and animal boxes aligned when the layout changes
    const syncAllBboxes = () => {
      document.querySelectorAll("#neighborTiles .animal-bbox").forEach((b) => {
        if (b._bbox && b._img) placeBbox(b, b._img, b._bbox);
      });
      if (imageDialog.open && activeDialogBbox) {
        placeBbox($("dialogBbox"), $("dialogImg"), activeDialogBbox);
      }
    };
    const ro = new ResizeObserver(() => {
      syncSpatialSquare();
      syncAllBboxes();
    });
    ro.observe($("spatialPair"));
    ro.observe($("neighborTiles"));
    ro.observe($("dialogImgWrap"));
    ro.observe($("dialogImg"));
    const chartObserver = new ResizeObserver((entries) => {
      for (const { target } of entries) {
        if (target.id === "layerChart") renderCol1();
        else renderCol3();
      }
    });
    chartObserver.observe($("layerChart"));
    chartObserver.observe($("rowChart"));
    window.addEventListener("resize", syncAllBboxes);
    syncSpatialSquare();
  }

  async function init() {
    try {
      const resp = await fetch(DATA_URL, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.data = await resp.json();
      wireControls();
      renderAll();
      syncSpatialSquare();
    } catch (err) {
      document.body.innerHTML = `<div style="padding:24px;font-family:sans-serif">Failed to load ${DATA_URL}: ${err}</div>`;
    }
  }

  init();
})();
