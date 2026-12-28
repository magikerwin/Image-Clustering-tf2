const DATA_URL = "./data/mnist_studio.json?v=2";

// Distinct, colorblind-friendly palette tuned for obsidian #101218 ground.
const DIGIT_COLORS = [
    "#38BDF8", // 0 - sky cyan
    "#FBBF24", // 1 - amber
    "#2DD4BF", // 2 - teal
    "#FF6B42", // 3 - signal orange
    "#A78BFA", // 4 - violet (highlighted in specimen #1078)
    "#34D399", // 5 - emerald
    "#F472B6", // 6 - rose
    "#60A5FA", // 7 - cobalt sky
    "#FB923C", // 8 - tangerine
    "#E2E8F0", // 9 - chalk (impostor #4918)
];

const MORPH_STAGES = [
    { t: 0, key: "raw_pixels", label: "Raw Pixels · 784-D", short: "Raw" },
    { t: 1, key: "conv_ae", label: "Conv-AE · 10-D", short: "Conv-AE" },
    { t: 2, key: "best_unsupervised", label: "DEC (KL) · 10-D", short: "DEC" },
    { t: 3, key: "supervised_cnn", label: "Oracle CNN · 10-D", short: "Oracle" },
];

const state = {
    data: null,
    resultsByKey: {},
    view: window.location.hash === "#report" ? "report" : "lab",
    lens: "morph",
    morphT: 0.0,
    playing: false,
    rafId: null,
    lastTs: 0,
    digitFilter: -1, // -1 = all digits
    showErrors: false,
    paradoxMode: "l2",
    beta: 2.0,
    reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
};

const $ = (id) => document.getElementById(id);

function easeInOutCubic(x) {
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function setStatus(text, kind = "ok") {
    const el = $("data-status");
    if (!el) return;
    el.textContent = text;
    el.className = "status-badge" + (kind === "loading" ? " loading" : kind === "error" ? " error" : "");
}

function stopPlayback() {
    state.playing = false;
    if (state.rafId !== null) {
        cancelAnimationFrame(state.rafId);
        state.rafId = null;
    }
    const btn = $("morph-play-btn");
    if (btn) btn.textContent = "Play ▶";
}

function startPlayback() {
    if (!state.data) return;
    if (state.reducedMotion) {
        // Respect reduced motion by stepping immediately to DEC (stage 2) or Oracle (3).
        state.morphT = state.morphT < 2 ? 2 : state.morphT < 3 ? 3 : 0;
        syncMorphControls();
        renderLab();
        return;
    }
    if (state.morphT >= 2.98) {
        state.morphT = 0;
    }
    state.playing = true;
    state.lastTs = 0;
    $("morph-play-btn").textContent = "Pause ❚❚";
    const speed = 0.55; // stages per second (~5.5s full journey)

    function tick(ts) {
        if (!state.playing || state.view !== "lab" || state.lens !== "morph") {
            stopPlayback();
            return;
        }
        if (state.lastTs === 0) state.lastTs = ts;
        const dt = Math.min(0.05, (ts - state.lastTs) / 1000);
        state.lastTs = ts;

        state.morphT = Math.min(3.0, state.morphT + dt * speed);
        syncMorphControls();
        renderLab();

        if (state.morphT >= 3.0) {
            stopPlayback();
        } else {
            state.rafId = requestAnimationFrame(tick);
        }
    }
    state.rafId = requestAnimationFrame(tick);
}

function setView(nextView, { updateHash = true, scrollTop = false } = {}) {
    state.view = nextView === "report" ? "report" : "lab";
    const isLab = state.view === "lab";
    if (!isLab) stopPlayback();

    $("view-lab").hidden = !isLab;
    $("view-report").hidden = isLab;

    document.querySelectorAll(".view-tab").forEach((btn) => {
        const active = btn.dataset.view === state.view;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
    });

    if (updateHash) {
        const targetHash = isLab ? "" : "#report";
        if (window.location.hash !== targetHash) {
            history.replaceState(null, "", targetHash || window.location.pathname + window.location.search);
        }
    }

    if (scrollTop) {
        window.scrollTo({ top: 0, behavior: "auto" });
    }

    if (isLab && state.data) {
        requestAnimationFrame(() => renderLab());
    }
}

function setLens(nextLens, { autoPlay = false } = {}) {
    if (nextLens !== "morph") stopPlayback();
    state.lens = nextLens;

    document.querySelectorAll("#lens-tabs .tab-btn").forEach((btn) => {
        const active = btn.dataset.lens === nextLens;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".story-beat").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.beat === nextLens);
    });

    $("panel-morph").hidden = nextLens !== "morph";
    $("panel-paradox").hidden = nextLens !== "paradox";
    $("panel-sharpen").hidden = nextLens !== "sharpen";

    const titles = {
        morph: "Manifold Morph · 400 Held-Out MNIST Digits",
        paradox: "Pixel Paradox · Real 28×28 MNIST Specimen #1078",
        sharpen: "Student-t Sharpening · q → p (#1078)",
    };
    const hints = {
        morph: "Scrub from Raw Pixels (0) → Conv-AE (1) → DEC (2) → Supervised Oracle (3)",
        paradox: "Compare #1078 (true 4) against its nearest raw-pixel neighbor #4918 (digit 9)",
        sharpen: "Drag β to see how squaring q and normalizing cluster frequency sharpens confidence",
    };
    const banners = {
        morph: `<strong>Watch raw pixel distance break down:</strong> Press <strong>Play ▶</strong> or drag the scrub bar to watch 400 identical MNIST test digits untangle as a learned 10-D bottleneck replaces raw Euclidean pixel distance.`,
        paradox: `<strong>Why raw L2 fools k-Means++:</strong> Digit <strong><code>4</code> (#1078)</strong> sits closer in pixel space to a <strong><code>9</code> (#4918, L2 = 5.235)</strong> than to its nearest real <code>4</code> (L2 = 5.422). Toggle recovery to see DEC/IDEC fix it without labels.`,
        sharpen: `<strong>How DEC self-trains without labels:</strong> Squaring soft assignments <code>q<sup>β</sup> / f<sub>j</sub></code> boosts confident guesses (<code>0.594 → 0.941</code>) and crushes ambiguity—driving KL divergence toward crisp islands.`,
    };

    $("stage-title").textContent = titles[nextLens];
    $("stage-hint").textContent = hints[nextLens];
    $("intuition-banner").innerHTML = banners[nextLens];

    renderLegend();
    renderLab();

    if (autoPlay && nextLens === "morph") {
        state.morphT = 0;
        syncMorphControls();
        startPlayback();
    }
}

function legendItem(color, label) {
    return `<span class="legend-item"><span class="legend-swatch" style="background:${color}"></span>${label}</span>`;
}

function renderLegend() {
    const el = $("stage-legend");
    if (!el) return;
    if (state.lens === "morph") {
        el.innerHTML =
            legendItem(DIGIT_COLORS[4], "4") +
            legendItem(DIGIT_COLORS[9], "9") +
            legendItem(DIGIT_COLORS[0], "0") +
            legendItem(DIGIT_COLORS[1], "1") +
            (state.showErrors ? legendItem("#FF5A2C", "Error Ring") : "");
    } else if (state.lens === "paradox") {
        el.innerHTML =
            legendItem("#A78BFA", "True 4 (#1078)") +
            legendItem("#FF5A2C", "|Δ Pixel| / Impostor");
    } else {
        el.innerHTML =
            legendItem("#38BDF8", "Soft q(y)") +
            legendItem("#2DD4BF", "Target p(y)");
    }
}

function populateDigitFilter() {
    const el = $("digit-filter");
    const items = [`<button type="button" class="digit-btn active" data-digit="-1">All</button>`];
    for (let d = 0; d < 10; d++) {
        items.push(
            `<button type="button" class="digit-btn" data-digit="${d}"><span class="digit-dot" style="background:${DIGIT_COLORS[d]}"></span>${d}</button>`
        );
    }
    el.innerHTML = items.join("");
    el.querySelectorAll(".digit-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.digitFilter = Number(btn.dataset.digit);
            el.querySelectorAll(".digit-btn").forEach((b) => b.classList.toggle("active", b === btn));
            renderLab();
        });
    });
}

function getStageMetrics(t) {
    const i0 = Math.min(2, Math.floor(t));
    const i1 = Math.min(3, i0 + 1);
    const frac = t - i0;
    const mKey0 = MORPH_STAGES[i0].key === "best_unsupervised" ? state.data.config.best_unsupervised_key : MORPH_STAGES[i0].key;
    const mKey1 = MORPH_STAGES[i1].key === "best_unsupervised" ? state.data.config.best_unsupervised_key : MORPH_STAGES[i1].key;
    const r0 = state.resultsByKey[mKey0];
    const r1 = state.resultsByKey[mKey1];
    const lerp = (a, b) => a + (b - a) * frac;
    return {
        acc: lerp(r0.acc, r1.acc),
        nmi: lerp(r0.nmi, r1.nmi),
        ari: lerp(r0.ari, r1.ari),
        sil: lerp(r0.silhouette, r1.silhouette),
        nearestStage: MORPH_STAGES[Math.round(t)],
    };
}

function syncMorphControls() {
    $("morph-slider").value = state.morphT.toFixed(2);
    const nearest = Math.round(state.morphT);
    document.querySelectorAll("#morph-stops .contrast-btn").forEach((btn) => {
        btn.classList.toggle("active", Number(btn.dataset.stage) === nearest);
    });
    if (!state.data) return;
    const m = getStageMetrics(state.morphT);
    $("morph-metrics").innerHTML = `
        <div class="mini-stat"><span class="ms-label">Hungarian ACC</span><span class="ms-val teal">${(m.acc * 100).toFixed(1)}%</span></div>
        <div class="mini-stat"><span class="ms-label">NMI</span><span class="ms-val cyan">${m.nmi.toFixed(4)}</span></div>
        <div class="mini-stat"><span class="ms-label">ARI</span><span class="ms-val">${m.ari.toFixed(4)}</span></div>
        <div class="mini-stat"><span class="ms-label">Silhouette</span><span class="ms-val orange">${m.sil.toFixed(4)}</span></div>
    `;
}

function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
}

function drawMorphStage(ctx, W, H) {
    const lp = state.data.latent_projection;
    const t = state.morphT;
    const i0 = Math.min(2, Math.floor(t));
    const i1 = Math.min(3, i0 + 1);
    const localF = easeInOutCubic(Math.max(0, Math.min(1, t - i0)));

    const c0 = lp[MORPH_STAGES[i0].key].coords;
    const c1 = lp[MORPH_STAGES[i1].key].coords;
    const labels = lp.labels;
    const errors = lp.best_unsupervised_error;

    const padX = W < 420 ? 22 : 34;
    const padTop = 34;
    const padBot = 28;
    const plotW = W - padX * 2;
    const plotH = H - padTop - padBot;
    const side = Math.min(plotW, plotH);
    const ox = (W - side) / 2;
    const oy = padTop + (plotH - side) / 2;

    // Subtle crosshair axes
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox, oy, side, side);
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(ox + side / 2, oy);
    ctx.lineTo(ox + side / 2, oy + side);
    ctx.moveTo(ox, oy + side / 2);
    ctx.lineTo(ox + side, oy + side / 2);
    ctx.stroke();
    ctx.restore();

    // Axis title
    const m = getStageMetrics(t);
    ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#B8BAC6";
    ctx.textBaseline = "middle";
    ctx.fillText(`PC1–PC2 · ${m.nearestStage.label}`, ox, 16);

    const hasFilter = state.digitFilter >= 0;
    const centroids = Array.from({ length: 10 }, () => ({ sx: 0, sy: 0, n: 0 }));

    // Draw dimmed background points first, highlighted points on top.
    for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < labels.length; i++) {
            const d = labels[i];
            const isHi = !hasFilter || d === state.digitFilter;
            if ((pass === 0 && isHi) || (pass === 1 && !isHi)) continue;

            const nx = c0[i][0] + (c1[i][0] - c0[i][0]) * localF;
            const ny = c0[i][1] + (c1[i][1] - c0[i][1]) * localF;
            const px = ox + (nx * 0.45 + 0.5) * side;
            const py = oy + (0.5 - ny * 0.45) * side;

            if (pass === 1) {
                centroids[d].sx += px;
                centroids[d].sy += py;
                centroids[d].n += 1;
            }

            const r = hasFilter && isHi ? 4.4 : W < 420 ? 3.2 : 3.8;
            ctx.beginPath();
            ctx.arc(px, py, r, 0, Math.PI * 2);
            ctx.fillStyle = DIGIT_COLORS[d];
            ctx.globalAlpha = isHi ? 0.92 : 0.14;
            ctx.fill();

            if (state.showErrors && errors[i] && isHi) {
                ctx.beginPath();
                ctx.arc(px, py, r + 2.2, 0, Math.PI * 2);
                ctx.strokeStyle = "#FF5A2C";
                ctx.lineWidth = 1.4;
                ctx.globalAlpha = 0.92;
                ctx.stroke();
            }
        }
    }
    ctx.globalAlpha = 1;

    // Draw crisp centroid digit tags when not mid-filter or for the active digit
    ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let d = 0; d < 10; d++) {
        const c = centroids[d];
        if (c.n === 0) continue;
        if (hasFilter && d !== state.digitFilter) continue;
        const cx = c.sx / c.n;
        const cy = c.sy / c.n;
        ctx.fillStyle = "rgba(16, 18, 24, 0.86)";
        ctx.beginPath();
        ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = DIGIT_COLORS[d];
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = "#F4F0E6";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(d), cx, cy + 0.5);
    }
    ctx.textAlign = "left";

    // Subtle footer inside canvas showing morph progress
    const barY = H - 14;
    ctx.fillStyle = "rgba(255,255,255,0.1)";
    roundRect(ctx, ox, barY, side, 4, 2);
    ctx.fill();
    ctx.fillStyle = "#2DD4BF";
    roundRect(ctx, ox, barY, Math.max(6, (t / 3) * side), 4, 2);
    ctx.fill();

    $("pill-primary").textContent = m.nearestStage.label;
    $("pill-secondary").textContent = `ACC ${(m.acc * 100).toFixed(1)}%`;
}

function drawDigitMatrix(ctx, mat, x, y, size, mode = "gray") {
    const off = document.createElement("canvas");
    off.width = 28;
    off.height = 28;
    const octx = off.getContext("2d");
    const img = octx.createImageData(28, 28);
    for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
            const v = Math.max(0, Math.min(1, mat[r][c]));
            const idx = (r * 28 + c) * 4;
            if (mode === "diff") {
                img.data[idx] = Math.round(255 * Math.min(1, v * 1.45));
                img.data[idx + 1] = Math.round(90 * v);
                img.data[idx + 2] = Math.round(44 * v);
                img.data[idx + 3] = 255;
            } else {
                const g = Math.round(18 + v * 230);
                img.data[idx] = mode === "violet" ? Math.round(18 + v * 167) : g;
                img.data[idx + 1] = mode === "violet" ? Math.round(18 + v * 139) : g;
                img.data[idx + 2] = mode === "violet" ? Math.round(24 + v * 231) : g;
                img.data[idx + 3] = 255;
            }
        }
    }
    octx.putImageData(img, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, x, y, size, size);
    ctx.restore();
}

function drawParadoxStage(ctx, W, H) {
    const fs = state.data.failure_specimen;
    const compact = W < 420;
    const pad = compact ? 12 : 22;

    if (state.paradoxMode === "l2") {
        // Draw 3 real 28x28 tiles: #1078 (4), #4918 (9), and |diff|
        const gap = compact ? 10 : 18;
        const maxTile = Math.floor((W - pad * 2 - gap * 2) / 3);
        const tile = Math.max(76, Math.min(maxTile, H * 0.44));
        const totalW = tile * 3 + gap * 2;
        const sx = (W - totalW) / 2;
        const sy = compact ? 52 : 66;

        const diff = fs.image_28x28.map((row, r) => row.map((v, c) => Math.abs(v - fs.nearest_other_28x28[r][c])));
        const cards = [
            {
                title: compact ? "#1078 (4)" : "#1078 · True 4",
                sub: compact ? "True digit" : "Query digit",
                mat: fs.image_28x28,
                mode: "violet",
                border: "#A78BFA",
            },
            {
                title: compact ? "#4918 (9)" : "#4918 · Impostor 9",
                sub: compact ? `L2 = ${fs.nearest_other_l2.toFixed(3)}` : `Nearest L2 = ${fs.nearest_other_l2.toFixed(3)}`,
                mat: fs.nearest_other_28x28,
                mode: "gray",
                border: "#FF5A2C",
            },
            {
                title: compact ? "|Δ Pixel|" : "|Δ Pixel| Map",
                sub: compact ? "Stroke diff" : "Only stroke shifts",
                mat: diff,
                mode: "diff",
                border: "#F59E0B",
            },
        ];

        cards.forEach((card, i) => {
            const x = sx + i * (tile + gap);
            ctx.fillStyle = "#171A24";
            roundRect(ctx, x - 3, sy - 3, tile + 6, tile + 6, 8);
            ctx.fill();
            drawDigitMatrix(ctx, card.mat, x, sy, tile, card.mode);
            ctx.strokeStyle = card.border;
            ctx.lineWidth = 1.8;
            roundRect(ctx, x, sy, tile, tile, 5);
            ctx.stroke();

            ctx.font = compact ? "700 9.5px ui-monospace, monospace" : "700 10.5px ui-monospace, monospace";
            ctx.fillStyle = "#F4F0E6";
            ctx.textAlign = "center";
            ctx.fillText(card.title, x + tile / 2, sy - 14);
            ctx.font = compact ? "600 8.5px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace";
            ctx.fillStyle = "#B8BAC6";
            ctx.fillText(card.sub, x + tile / 2, sy + tile + 16);
        });
        ctx.textAlign = "left";

        // Distance comparison bars below
        const by = sy + tile + 48;
        const barW = Math.min(totalW, W - pad * 2);
        const bx = (W - barW) / 2;
        const maxD = 6.2;
        const rows = [
            { lbl: "Nearest 9 (#4918)", val: fs.nearest_other_l2, color: "#FF5A2C" },
            { lbl: "Nearest 4 (#3653)", val: fs.nearest_same_l2, color: "#2DD4BF" },
        ];
        rows.forEach((r, idx) => {
            const y = by + idx * 42;
            ctx.font = "700 10px ui-monospace, monospace";
            ctx.fillStyle = "#F4F0E6";
            ctx.fillText(r.lbl, bx, y);
            ctx.fillStyle = r.color;
            ctx.textAlign = "right";
            ctx.fillText(`L2 = ${r.val.toFixed(3)}`, bx + barW, y);
            ctx.textAlign = "left";

            ctx.fillStyle = "rgba(255,255,255,0.08)";
            roundRect(ctx, bx, y + 8, barW, 14, 7);
            ctx.fill();
            ctx.fillStyle = r.color;
            roundRect(ctx, bx, y + 8, (r.val / maxD) * barW, 14, 7);
            ctx.fill();
        });

        $("paradox-readout").innerHTML = `In raw 784-D space, <strong>#1078 (4)</strong> is <code>${(fs.nearest_same_l2 - fs.nearest_other_l2).toFixed(3)}</code> closer in Euclidean pixel distance to impostor <strong>#4918 (9)</strong> than to its nearest real <code>4</code>—causing raw <code>k-Means++</code> to predict <strong>9</strong>.`;
        $("pill-primary").textContent = "Raw 784-D Space";
        $("pill-secondary").textContent = `Pred 9 (Wrong)`;
    } else {
        // DEC / IDEC Recovery bars for #1078 across all 10 digits
        const padL = 34;
        const padR = 16;
        const padT = 46;
        const padB = 42;
        const pw = W - padL - padR;
        const ph = H - padT - padB;
        const q = fs.idec_q_by_digit;
        const p = fs.idec_p_by_digit;

        ctx.font = "700 11px ui-monospace, monospace";
        ctx.fillStyle = "#F4F0E6";
        ctx.fillText("DEC / IDEC Assignment on #1078 (True Digit 4)", padL, 22);

        [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
            const gy = padT + ph * (1 - v);
            ctx.strokeStyle = "rgba(255,255,255,0.08)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(padL, gy);
            ctx.lineTo(W - padR, gy);
            ctx.stroke();
            ctx.font = "600 9px ui-monospace, monospace";
            ctx.fillStyle = "#94A3B8";
            ctx.textAlign = "right";
            ctx.fillText(v.toFixed(2), padL - 6, gy + 3);
        });
        ctx.textAlign = "left";

        const step = pw / 10;
        const bw = Math.max(5, Math.min(14, step * 0.34));
        for (let d = 0; d < 10; d++) {
            const cx = padL + d * step + step / 2;
            const qh = q[d] * ph;
            const phBar = p[d] * ph;
            ctx.fillStyle = "#38BDF8";
            roundRect(ctx, cx - bw - 1, padT + ph - qh, bw, Math.max(1.5, qh), 2);
            ctx.fill();
            ctx.fillStyle = d === fs.true_label ? "#2DD4BF" : "rgba(45,212,191,0.55)";
            roundRect(ctx, cx + 1, padT + ph - phBar, bw, Math.max(1.5, phBar), 2);
            ctx.fill();

            ctx.font = d === fs.true_label ? "700 11px ui-monospace, monospace" : "600 10px ui-monospace, monospace";
            ctx.fillStyle = d === fs.true_label ? "#2DD4BF" : "#B8BAC6";
            ctx.textAlign = "center";
            ctx.fillText(String(d), cx, H - 20);
        }
        ctx.textAlign = "left";

        $("paradox-readout").innerHTML = `Without seeing any labels, the learned 10-D convolutional manifold maps <strong>#1078</strong> cleanly to digit <strong>4</strong>: soft assignment <code>q(4) = ${q[4].toFixed(3)}</code> sharpens to target <code>p(4) = ${p[4].toFixed(3)}</code> (impostor <code>9</code> drops to <code>${p[9].toFixed(3)}</code>).`;
        $("pill-primary").textContent = "IDEC · 10-D Manifold";
        $("pill-secondary").textContent = `p(4) = ${(p[4] * 100).toFixed(1)}%`;
    }

    $("paradox-stats").innerHTML = `
        <div class="mini-stat"><span class="ms-label">L2 to #4918 (9)</span><span class="ms-val orange">${fs.nearest_other_l2.toFixed(3)}</span></div>
        <div class="mini-stat"><span class="ms-label">L2 to #3653 (4)</span><span class="ms-val teal">${fs.nearest_same_l2.toFixed(3)}</span></div>
        <div class="mini-stat"><span class="ms-label">Soft q(4)</span><span class="ms-val cyan">${(fs.idec_q_by_digit[4] * 100).toFixed(1)}%</span></div>
        <div class="mini-stat"><span class="ms-label">Target p(4)</span><span class="ms-val teal">${(fs.idec_p_by_digit[4] * 100).toFixed(1)}%</span></div>
    `;
}

function computeSharpened(q, f, beta) {
    const raw = q.map((qj, i) => Math.pow(Math.max(qj, 1e-8), beta) / Math.max(f[i], 1e-8));
    const total = raw.reduce((a, b) => a + b, 0);
    return raw.map((v) => v / Math.max(total, 1e-12));
}

function drawSharpenStage(ctx, W, H) {
    const fs = state.data.failure_specimen;
    const q = fs.idec_q_by_digit;
    const f = fs.cluster_freq_by_digit;
    const p = computeSharpened(q, f, state.beta);

    let kl = 0;
    let ent = 0;
    for (let i = 0; i < 10; i++) {
        if (p[i] > 1e-12) {
            kl += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12));
            ent -= p[i] * Math.log(p[i]);
        }
    }

    const padL = 36;
    const padR = 16;
    const padT = 48;
    const padB = 42;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const compact = W < 420;
    ctx.font = compact ? "700 10px ui-monospace, monospace" : "700 11px ui-monospace, monospace";
    ctx.fillStyle = "#F4F0E6";
    const sharpenTitle = compact
        ? `Sharpening: p_j ∝ q_j^${state.beta.toFixed(2)} / f_j`
        : `Generalized Sharpening: p_j ∝ q_j^${state.beta.toFixed(2)} / f_j`;
    ctx.fillText(sharpenTitle, padL, 22);

    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const gy = padT + ph * (1 - v);
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, gy);
        ctx.lineTo(W - padR, gy);
        ctx.stroke();
        ctx.font = "600 9px ui-monospace, monospace";
        ctx.fillStyle = "#94A3B8";
        ctx.textAlign = "right";
        ctx.fillText(`${Math.round(v * 100)}%`, padL - 6, gy + 3);
    });
    ctx.textAlign = "left";

    const step = pw / 10;
    const bw = Math.max(5, Math.min(16, step * 0.34));
    for (let d = 0; d < 10; d++) {
        const cx = padL + d * step + step / 2;
        const qh = q[d] * ph;
        const phBar = p[d] * ph;
        ctx.fillStyle = "#38BDF8";
        roundRect(ctx, cx - bw - 1, padT + ph - qh, bw, Math.max(1.5, qh), 2);
        ctx.fill();
        ctx.fillStyle = d === 4 ? "#2DD4BF" : "#FF6B42";
        roundRect(ctx, cx + 1, padT + ph - phBar, bw, Math.max(1.5, phBar), 2);
        ctx.fill();

        if (d === 4 || p[d] > 0.08) {
            ctx.font = "700 8.5px ui-monospace, monospace";
            ctx.fillStyle = d === 4 ? "#2DD4BF" : "#FF6B42";
            ctx.textAlign = "center";
            ctx.fillText(`${(p[d] * 100).toFixed(0)}%`, cx + bw / 2 + 1, padT + ph - phBar - 6);
        }

        ctx.font = d === 4 ? "700 11px ui-monospace, monospace" : "600 10px ui-monospace, monospace";
        ctx.fillStyle = d === 4 ? "#2DD4BF" : "#B8BAC6";
        ctx.textAlign = "center";
        ctx.fillText(String(d), cx, H - 20);
    }
    ctx.textAlign = "left";

    const note =
        Math.abs(state.beta - 1.0) < 0.06
            ? "At <strong>β = 1.0</strong>, only cluster-frequency normalization runs—uncertainty stays high."
            : Math.abs(state.beta - 2.0) < 0.06
            ? "At <strong>β = 2.0 (standard DEC)</strong>, exact parity matches the benchmark export (<code>p(4) = 0.941</code>)."
            : "Higher <strong>β</strong> accelerates collapse toward a single peak—risking confirmation bias if early assignments are wrong.";

    $("sharpen-readout").innerHTML = note;
    $("sharpen-stats").innerHTML = `
        <div class="mini-stat"><span class="ms-label">Target p(4)</span><span class="ms-val teal">${(p[4] * 100).toFixed(1)}%</span></div>
        <div class="mini-stat"><span class="ms-label">Impostor p(9)</span><span class="ms-val orange">${(p[9] * 100).toFixed(2)}%</span></div>
        <div class="mini-stat"><span class="ms-label">KL(P ‖ Q)</span><span class="ms-val cyan">${kl.toFixed(4)}</span></div>
        <div class="mini-stat"><span class="ms-label">Entropy H(P)</span><span class="ms-val">${ent.toFixed(3)}</span></div>
    `;
    $("pill-primary").textContent = `β = ${state.beta.toFixed(2)}`;
    $("pill-secondary").textContent = `p(4) ${(p[4] * 100).toFixed(1)}%`;
}

function renderLab() {
    if (!state.data || state.view !== "lab") return;
    const canvas = $("stage-canvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(rect.width);
    const H = Math.round(rect.height || W * (54 / 76));
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#101218";
    ctx.fillRect(0, 0, W, H);

    if (state.lens === "morph") {
        drawMorphStage(ctx, W, H);
    } else if (state.lens === "paradox") {
        drawParadoxStage(ctx, W, H);
    } else {
        drawSharpenStage(ctx, W, H);
    }
}

/* Report SVGs */
function svgEl(w, h, body, label) {
    return `<svg class="fig-panel-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${body}</svg>`;
}

function renderReport() {
    const results = state.data.results;
    const histories = state.data.histories;
    renderFigLeaderboard(results);
    renderFigAblations(histories);
    renderFigCurves(histories);
    renderFigAudit();
    renderBenchTable(results);
}

function renderFigLeaderboard(results) {
    const W = 340;
    const H = 236;
    const shortName = {
        raw_pixels: "Raw Pixels",
        pca: "PCA (10-D)",
        conv_ae: "Conv-AE",
        dec: "DEC (γ=0)",
        idec: "IDEC (γ=15)",
        simclr_lite: "SimCLR-Lite",
        supervised_cnn: "Oracle CNN",
    };
    const barColor = (r) =>
        r.key === "supervised_cnn"
            ? "#0369a1"
            : r.key === "dec" || r.key === "idec"
            ? "#0b7a75"
            : r.key === "conv_ae"
            ? "#14b8a6"
            : r.key === "simclr_lite"
            ? "#d97706"
            : "#94a3b8";

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Hungarian Accuracy (ACC)</text>`;
    results.forEach((r, i) => {
        const y = 34 + i * 28;
        const maxBar = 186;
        const w = r.acc * maxBar;
        left += `<text x="12" y="${y + 11}" font-size="9.2" font-weight="700" fill="#14151a">${shortName[r.key]}</text>`;
        left += `<rect x="92" y="${y + 1}" width="${maxBar}" height="14" rx="4" fill="#efeae0"/>`;
        left += `<rect x="92" y="${y + 1}" width="${w.toFixed(1)}" height="14" rx="4" fill="${barColor(r)}"/>`;
        left += `<text x="328" y="${y + 11}" text-anchor="end" font-size="9.2" font-weight="700" fill="#14151a">${(r.acc * 100).toFixed(1)}%</text>`;
    });

    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Silhouette Score (Cluster Separation)</text>`;
    results.forEach((r, i) => {
        const y = 34 + i * 28;
        const maxBar = 186;
        const w = Math.max(2, (r.silhouette / 0.85) * maxBar);
        right += `<text x="12" y="${y + 11}" font-size="9.2" font-weight="700" fill="#14151a">${shortName[r.key]}</text>`;
        right += `<rect x="92" y="${y + 1}" width="${maxBar}" height="14" rx="4" fill="#efeae0"/>`;
        right += `<rect x="92" y="${y + 1}" width="${w.toFixed(1)}" height="14" rx="4" fill="${barColor(r)}"/>`;
        right += `<text x="328" y="${y + 11}" text-anchor="end" font-size="9.2" font-weight="700" fill="#14151a">${r.silhouette.toFixed(3)}</text>`;
    });

    $("fig-leaderboard").innerHTML =
        svgEl(W, H, left, "Hungarian ACC across 7 MNIST methods") +
        svgEl(W, H, right, "Silhouette score across 7 MNIST methods");
}

function renderFigAblations(histories) {
    const W = 340;
    const H = 204;
    const groups = [
        { label: "Conv-AE", d16: 0.5631, d10: 0.6251 },
        { label: "DEC", d16: 0.5682, d10: 0.6769 },
        { label: "IDEC", d16: 0.5699, d10: 0.6758 },
    ];
    const padL = 36;
    const padR = 14;
    const padT = 38;
    const padB = 34;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const minY = 0.45;
    const maxY = 0.74;

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Bottleneck size: latent_dim 16 vs. 10</text>`;
    left += `<rect x="12" y="25" width="8" height="8" rx="2" fill="#94a3b8"/><text x="23" y="32" font-size="8.6" fill="#4c4d57">dim = 16</text>`;
    left += `<rect x="80" y="25" width="8" height="8" rx="2" fill="#0b7a75"/><text x="91" y="32" font-size="8.6" fill="#4c4d57">dim = 10 (+6 to +11 pts)</text>`;

    [0.5, 0.6, 0.7].forEach((v) => {
        const gy = padT + ph * (1 - (v - minY) / (maxY - minY));
        left += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb"/>`;
        left += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8.4" fill="#6b7280">${Math.round(v * 100)}%</text>`;
    });

    const gW = pw / groups.length;
    groups.forEach((g, i) => {
        const cx = padL + i * gW + gW / 2;
        const bw = 24;
        const h16 = ((g.d16 - minY) / (maxY - minY)) * ph;
        const h10 = ((g.d10 - minY) / (maxY - minY)) * ph;
        left += `<rect x="${(cx - bw - 2).toFixed(1)}" y="${(padT + ph - h16).toFixed(1)}" width="${bw}" height="${h16.toFixed(1)}" rx="2" fill="#94a3b8"/>`;
        left += `<text x="${(cx - bw / 2 - 2).toFixed(1)}" y="${(padT + ph - h16 - 4).toFixed(1)}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#4c4d57">${(g.d16 * 100).toFixed(1)}</text>`;
        left += `<rect x="${(cx + 2).toFixed(1)}" y="${(padT + ph - h10).toFixed(1)}" width="${bw}" height="${h10.toFixed(1)}" rx="2" fill="#0b7a75"/>`;
        left += `<text x="${(cx + bw / 2 + 2).toFixed(1)}" y="${(padT + ph - h10 - 4).toFixed(1)}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#0b7a75">${(g.d10 * 100).toFixed(1)}</text>`;
        left += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#14151a">${g.label}</text>`;
    });

    // Right: IDEC reconstruction MSE stability (gamma=15 real curve vs gamma=1 endpoint line)
    const rec = histories.idec_rec || [];
    const maxMse = 0.04;
    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">IDEC reconstruction MSE (γ = 15 vs. 1)</text>`;
    right += `<line x1="12" y1="29" x2="24" y2="29" stroke="#0b7a75" stroke-width="2.4"/><text x="27" y="32" font-size="8.6" fill="#4c4d57">γ=15 (real curve)</text>`;
    right += `<line x1="122" y1="29" x2="134" y2="29" stroke="#b82d10" stroke-width="2" stroke-dasharray="4 3"/><text x="137" y="32" font-size="8.6" fill="#4c4d57">γ=1 (drifted 3×)</text>`;

    [0.01, 0.02, 0.03, 0.04].forEach((v) => {
        const gy = padT + ph * (1 - v / maxMse);
        right += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb"/>`;
        right += `<text x="${padL - 4}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8" fill="#6b7280">${v.toFixed(2)}</text>`;
    });

    const g1y0 = padT + ph * (1 - 0.01292 / maxMse);
    const g1y1 = padT + ph * (1 - 0.03444 / maxMse);
    right += `<line x1="${padL}" y1="${g1y0.toFixed(1)}" x2="${W - padR}" y2="${g1y1.toFixed(1)}" stroke="#b82d10" stroke-width="2" stroke-dasharray="5 3"/>`;
    right += `<text x="${W - padR - 2}" y="${(g1y1 - 5).toFixed(1)}" text-anchor="end" font-size="8.2" font-weight="700" fill="#b82d10">0.0344</text>`;

    if (rec.length) {
        const pts = rec
            .map((val, i) => {
                const x = padL + (i / (rec.length - 1)) * pw;
                const y = padT + ph * (1 - val / maxMse);
                return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(" ");
        right += `<polyline points="${pts}" fill="none" stroke="#0b7a75" stroke-width="2.4" stroke-linejoin="round"/>`;
        const endY = padT + ph * (1 - rec[rec.length - 1] / maxMse);
        right += `<text x="${W - padR - 2}" y="${(endY - 5).toFixed(1)}" text-anchor="end" font-size="8.2" font-weight="700" fill="#0b7a75">${rec[rec.length - 1].toFixed(4)}</text>`;
    }
    [1, 5, 10, 15].forEach((ep) => {
        const x = padL + ((ep - 1) / 14) * pw;
        right += `<text x="${x.toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="8.4" fill="#6b7280">Ep ${ep}</text>`;
    });

    $("fig-ablations").innerHTML =
        svgEl(W, H, left, "Latent dimension ablation 16 vs 10") +
        svgEl(W, H, right, "IDEC reconstruction MSE stability");
}

function renderFigCurves(histories) {
    const W = 340;
    const H = 200;
    const padL = 36;
    const padR = 14;
    const padT = 36;
    const padB = 30;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const plotLine = (arr, minY, maxY, color) =>
        arr
            .map((v, i) => {
                const x = padL + (i / Math.max(arr.length - 1, 1)) * pw;
                const y = padT + ph * (1 - (v - minY) / (maxY - minY));
                return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(" ");

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Unsupervised ACC (15 epochs)</text>`;
    left += `<line x1="12" y1="27" x2="24" y2="27" stroke="#0b7a75" stroke-width="2.4"/><text x="27" y="30" font-size="8.6" fill="#4c4d57">DEC (γ=0)</text>`;
    left += `<line x1="90" y1="27" x2="102" y2="27" stroke="#0369a1" stroke-width="2.4"/><text x="105" y="30" font-size="8.6" fill="#4c4d57">IDEC (γ=15)</text>`;
    [0.62, 0.65, 0.68].forEach((v) => {
        const gy = padT + ph * (1 - (v - 0.61) / 0.08);
        left += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb"/>`;
        left += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8.2" fill="#6b7280">${Math.round(v * 100)}%</text>`;
    });
    left += `<polyline points="${plotLine(histories.dec_eval_acc, 0.61, 0.69, "#0b7a75")}" fill="none" stroke="#0b7a75" stroke-width="2.3"/>`;
    left += `<polyline points="${plotLine(histories.idec_eval_acc, 0.61, 0.69, "#0369a1")}" fill="none" stroke="#0369a1" stroke-width="2.1" stroke-dasharray="4 3"/>`;

    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">KL Divergence (KL(P ‖ Q))</text>`;
    right += `<line x1="12" y1="27" x2="24" y2="27" stroke="#0b7a75" stroke-width="2.4"/><text x="27" y="30" font-size="8.6" fill="#4c4d57">DEC KL</text>`;
    right += `<line x1="80" y1="27" x2="92" y2="27" stroke="#0369a1" stroke-width="2.4"/><text x="95" y="30" font-size="8.6" fill="#4c4d57">IDEC KL</text>`;
    [0.05, 0.10, 0.15, 0.20].forEach((v) => {
        const gy = padT + ph * (1 - v / 0.22);
        right += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb"/>`;
        right += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8.2" fill="#6b7280">${v.toFixed(2)}</text>`;
    });
    right += `<polyline points="${plotLine(histories.dec_kl, 0, 0.22, "#0b7a75")}" fill="none" stroke="#0b7a75" stroke-width="2.3"/>`;
    right += `<polyline points="${plotLine(histories.idec_kl, 0, 0.22, "#0369a1")}" fill="none" stroke="#0369a1" stroke-width="2.1" stroke-dasharray="4 3"/>`;

    [1, 5, 10, 15].forEach((ep) => {
        const x = padL + ((ep - 1) / 14) * pw;
        left += `<text x="${x.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="8.4" fill="#6b7280">Ep ${ep}</text>`;
        right += `<text x="${x.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="8.4" fill="#6b7280">Ep ${ep}</text>`;
    });

    $("fig-curves").innerHTML =
        svgEl(W, H, left, "15-epoch evaluation accuracy for DEC and IDEC") +
        svgEl(W, H, right, "15-epoch KL divergence for DEC and IDEC");
}

function renderFigAudit() {
    const W = 340;
    const H = 172;
    const leftCards = [
        { title: "Broken Colab URLs", desc: "Pointed to legacy magikerwin1993 repo slug" },
        { title: "Keras 3 Sequential.input crash", desc: "AttributeError wrapping Functional projector" },
        { title: "Eval Dropout & metric leak", desc: "training=True in eval_step, unreset shared acc_fn" },
    ];
    const rightCards = [
        { title: "Updated magikerwin links", desc: "All 3 notebooks point to active repository" },
        { title: "Explicit Functional Input", desc: "Clean Keras 3 fc2 / embedding extraction" },
        { title: "Isolated resettable metrics", desc: "training=False + 11 automated pytest guards" },
    ];

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#b82d10">Legacy 2021 Notebook Issues</text>`;
    leftCards.forEach((c, i) => {
        const y = 30 + i * 44;
        left += `<rect x="12" y="${y}" width="316" height="36" rx="8" fill="#fef2f2" stroke="#fecaca"/>`;
        left += `<text x="22" y="${y + 14}" font-size="9.6" font-weight="700" fill="#991b1b">${c.title}</text>`;
        left += `<text x="22" y="${y + 27}" font-size="8.6" fill="#7f1d1d">${c.desc}</text>`;
    });

    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#0b7a75">Verified Keras 3 Pipeline</text>`;
    rightCards.forEach((c, i) => {
        const y = 30 + i * 44;
        right += `<rect x="12" y="${y}" width="316" height="36" rx="8" fill="#f0fdfa" stroke="#99f6e4"/>`;
        right += `<text x="22" y="${y + 14}" font-size="9.6" font-weight="700" fill="#115e59">${c.title}</text>`;
        right += `<text x="22" y="${y + 27}" font-size="8.6" fill="#134e4a">${c.desc}</text>`;
    });

    $("fig-audit").innerHTML =
        svgEl(W, H, left, "Legacy 2021 notebook issues") +
        svgEl(W, H, right, "Verified Keras 3 pipeline fixes");
}

function renderBenchTable(results) {
    const unsup = results.filter((r) => r.supervision !== "Supervised");
    const bestAcc = Math.max(...unsup.map((r) => r.acc));
    const bestNmi = Math.max(...unsup.map((r) => r.nmi));
    const bestAri = Math.max(...unsup.map((r) => r.ari));
    const bestSil = Math.max(...unsup.map((r) => r.silhouette));
    const bestMs = Math.min(...results.map((r) => r.infer_ms));

    const tbody = document.querySelector("#bench-table tbody");
    tbody.innerHTML = results
        .map((r) => {
            const pillCls = r.supervision === "Supervised" ? "oracle" : "unsup";
            const c = (ok) => (ok ? ' class="num best"' : ' class="num"');
            return `<tr>
                <td><strong>${r.name}</strong></td>
                <td><span class="sup-pill ${pillCls}">${r.supervision}</span></td>
                <td${c(r.acc === bestAcc)}>${(r.acc * 100).toFixed(2)}%</td>
                <td${c(r.nmi === bestNmi)}>${r.nmi.toFixed(4)}</td>
                <td${c(r.ari === bestAri)}>${r.ari.toFixed(4)}</td>
                <td${c(r.silhouette === bestSil)}>${r.silhouette.toFixed(4)}</td>
                <td class="num">${r.params ? Math.round(r.params / 1000) + "K" : "0"}</td>
                <td${c(r.infer_ms === bestMs)}>${r.infer_ms.toFixed(1)}</td>
            </tr>`;
        })
        .join("");
}

function wireEvents() {
    document.querySelectorAll(".view-tab").forEach((btn) => {
        btn.addEventListener("click", () => setView(btn.dataset.view));
    });
    document.querySelectorAll("[data-goto-view]").forEach((btn) => {
        btn.addEventListener("click", () => setView(btn.dataset.gotoView, { scrollTop: true }));
    });
    document.querySelectorAll("#lens-tabs .tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => setLens(btn.dataset.lens));
    });
    document.querySelectorAll(".story-beat").forEach((btn) => {
        btn.addEventListener("click", () => setLens(btn.dataset.beat, { autoPlay: btn.dataset.beat === "morph" }));
    });

    $("morph-play-btn").addEventListener("click", () => {
        if (state.playing) stopPlayback();
        else startPlayback();
    });
    $("morph-slider").addEventListener("input", (e) => {
        stopPlayback();
        state.morphT = Number(e.target.value);
        syncMorphControls();
        renderLab();
    });
    document.querySelectorAll("#morph-stops .contrast-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            stopPlayback();
            state.morphT = Number(btn.dataset.stage);
            syncMorphControls();
            renderLab();
        });
    });
    $("show-errors-toggle").addEventListener("change", (e) => {
        state.showErrors = e.target.checked;
        renderLegend();
        renderLab();
    });

    document.querySelectorAll("#paradox-toggle .contrast-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.paradoxMode = btn.dataset.pmode;
            document.querySelectorAll("#paradox-toggle .contrast-btn").forEach((b) =>
                b.classList.toggle("active", b === btn)
            );
            renderLab();
        });
    });

    $("sharpen-slider").addEventListener("input", (e) => {
        state.beta = Number(e.target.value);
        $("sharpen-val").textContent = state.beta.toFixed(2);
        document.querySelectorAll("#sharpen-presets .contrast-btn").forEach((b) =>
            b.classList.toggle("active", Math.abs(Number(b.dataset.beta) - state.beta) < 0.03)
        );
        renderLab();
    });
    document.querySelectorAll("#sharpen-presets .contrast-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.beta = Number(btn.dataset.beta);
            $("sharpen-slider").value = String(state.beta);
            $("sharpen-val").textContent = state.beta.toFixed(2);
            document.querySelectorAll("#sharpen-presets .contrast-btn").forEach((b) =>
                b.classList.toggle("active", b === btn)
            );
            renderLab();
        });
    });

    $("open-paradox-lab-btn").addEventListener("click", () => {
        setView("lab", { scrollTop: true });
        setLens("paradox");
    });

    window.addEventListener("hashchange", () => {
        setView(window.location.hash === "#report" ? "report" : "lab", { updateHash: false });
    });
    window.addEventListener("resize", () => {
        if (state.view === "lab") renderLab();
    });
}

async function init() {
    populateDigitFilter();
    wireEvents();
    setView(state.view, { updateHash: false });
    renderLegend();

    try {
        const res = await fetch(DATA_URL);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        state.data = await res.json();
        state.resultsByKey = Object.fromEntries(state.data.results.map((r) => [r.key, r]));
        syncMorphControls();
        renderReport();
        setStatus(`Ready · ${state.data.latent_projection.sample_size} MNIST digits`, "ok");
        renderLab();
    } catch (err) {
        setStatus("Load failed", "error");
        $("intuition-banner").textContent = `Could not load ${DATA_URL}: ${err.message}`;
    }
}

init();
