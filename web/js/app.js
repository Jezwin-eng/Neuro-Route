/* The play page. Flow: attach files (uploaded as you add them) -> Enter -> a giant pac-man eats the stage -> loader -> only the result.
   All text from the server is put in the page with textContent, never as HTML. */
(function () {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s);
  const HDR = { "X-NeuroRoute": "1" };
  const EXAMPLES = ['Say "Hello world" in a girl voice', "What is the capital of France?", "Create an image of a lighthouse at night", "What is in this image? Read any text you can see."];
  const state = { files: [], busy: false, limits: { max_files: 20, max_file_mb: 200, max_upload_mb: 500 }, lastText: "", job: "", pollTimer: null, loaderTimer: null };

  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) { if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v); }
    kids.flat().forEach((c) => { if (c != null && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c))); });
    return e;
  }
  const fmtSize = (n) => (n < 1024 ? n + " B" : n < 1048576 ? (n / 1024).toFixed(0) + " KB" : (n / 1048576).toFixed(1) + " MB");
  const clock = (s) => String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0");
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const show = (id) => { ["stage", "loader", "result"].forEach((s) => { $("#" + s).hidden = s !== id; }); };

  /* ------------------------------------------------------------------ health pill ------------------------------------------------ */
  async function health() {
    const pill = $("#pill"), txt = $("#pilltext"), box = $("#pillbox");
    try {
      const r = await (await fetch("/api/health")).json();
      if (r.limits) state.limits = r.limits;
      const bad = r.checks.filter((c) => !c.ok);
      pill.className = "pill disp " + (!r.ready ? "bad" : bad.length ? "warn" : "ok");
      txt.textContent = !r.ready ? "NOT STARTED" : bad.length ? bad.length + " MISSING" : "READY";
      box.replaceChildren(
        ...(r.ready ? [] : [h("p", { class: "badrow" }, "The system did not start: " + r.error)]),
        ...r.checks.map((c) => h("p", { class: c.ok ? "okrow" : "badrow" }, (c.ok ? "✓ " : "✗ ") + c.name, c.fix ? h("br") : null, c.fix ? h("code", {}, c.fix) : null)));
    } catch (e) { pill.className = "pill disp bad"; txt.textContent = "OFFLINE"; box.replaceChildren(h("p", { class: "badrow" }, "Cannot reach the local server. Is python app/server.py still running?")); }
  }
  $("#pill").addEventListener("click", () => { const b = $("#pillbox"); b.hidden = !b.hidden; $("#pill").setAttribute("aria-expanded", String(!b.hidden)); });

  /* ------------------------------------------------------------------ files ------------------------------------------------------- */
  const drop = $("#drop"), input = $("#file");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { addFiles([...input.files]); input.value = ""; });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles([...(e.dataTransfer ? e.dataTransfer.files : [])]));
  addEventListener("dragover", (e) => e.preventDefault());                       // a file dropped beside the zone must not navigate away
  addEventListener("drop", (e) => { if (!drop.contains(e.target)) { e.preventDefault(); if ($("#stage").hidden === false && !state.busy) addFiles([...e.dataTransfer.files]); } });
  addEventListener("paste", (e) => { const fs = [...(e.clipboardData ? e.clipboardData.files : [])]; if (fs.length && !state.busy && !$("#stage").hidden) addFiles(fs); });

  function addFiles(list) {
    $("#err").textContent = "";
    for (const f of list) {
      if (state.files.length >= state.limits.max_files) { $("#err").textContent = "At most " + state.limits.max_files + " files per request."; break; }
      if (state.files.some((x) => x.name === f.name && x.size === f.size)) continue;
      const it = { key: Math.random().toString(36).slice(2), file: f, name: f.name, size: f.size, id: null, pct: 0, state: "up", err: "", xhr: null, done: null };
      if (f.size > state.limits.max_file_mb * 1048576) { it.state = "err"; it.err = "too big (max " + state.limits.max_file_mb + " MB)"; }
      else if (f.size === 0) { it.state = "err"; it.err = "empty file"; }
      state.files.push(it);
      it.done = it.state === "err" ? Promise.resolve(it) : upload(it);
    }
    renderChips();
  }
  function upload(it) {
    return new Promise((resolve) => {
      const x = new XMLHttpRequest(); it.xhr = x;
      x.open("PUT", "/api/upload?name=" + encodeURIComponent(it.name));
      x.setRequestHeader("X-NeuroRoute", "1");
      x.upload.onprogress = (e) => { if (e.lengthComputable) { it.pct = Math.round((e.loaded / e.total) * 100); renderChips(); } };
      x.onload = () => { let j = {}; try { j = JSON.parse(x.responseText); } catch (e) { /* not json */ }
        if (x.status === 200) { it.id = j.id; it.state = "ok"; it.pct = 100; } else { it.state = "err"; it.err = j.error || "upload failed"; } renderChips(); resolve(it); };
      x.onerror = () => { it.state = "err"; it.err = "upload failed"; renderChips(); resolve(it); };
      x.onabort = () => resolve(it);
      x.send(it.file);
    });
  }
  function kindIcon(name) {
    const e = name.toLowerCase().split(".").pop();
    if (["png", "jpg", "jpeg", "gif", "webp", "bmp"].includes(e)) return "image";
    if (["mp3", "wav", "ogg", "flac", "m4a"].includes(e)) return "speaker";
    if (["mp4", "mov", "mkv", "webm", "avi"].includes(e)) return "film";
    if (["pdf", "docx", "doc"].includes(e)) return "doc";
    if (["zip", "tar", "gz", "tgz"].includes(e)) return "lock";
    return "text";
  }
  function renderChips() {
    $("#chips").replaceChildren(...state.files.map((it) => {
      const li = h("li", { class: "chip eat " + (it.state === "err" ? "err" : it.state === "ok" ? "done" : ""), style: "--p:" + it.pct + "%", title: it.err || it.name },
        h("span", { "data-icon": it.state === "err" ? "cross" : kindIcon(it.name), "data-size": "3" }),
        h("span", { class: "nm" }, it.name), h("span", { class: "sz" }, it.err ? it.err : fmtSize(it.size)),
        h("button", { class: "x", type: "button", "aria-label": "Remove " + it.name, onclick: () => { if (it.xhr && it.state === "up") it.xhr.abort(); state.files = state.files.filter((x) => x !== it); renderChips(); } }, "×"),
        it.state !== "err" ? h("span", { class: "bar" }) : null);
      return li;
    }));
    PX.mountIcons($("#chips"));
  }

  /* ------------------------------------------------------------------ text bar ---------------------------------------------------- */
  const text = $("#text");
  function grow() { text.style.height = "auto"; text.style.height = Math.min(text.scrollHeight, 160) + "px"; }
  text.addEventListener("input", grow);
  text.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#bar").requestSubmit(); } });
  $("#examples").replaceChildren(...EXAMPLES.map((t) => h("button", { class: "ex", type: "button", onclick: () => { text.value = t; grow(); text.focus(); } }, t)));
  $("#bar").addEventListener("submit", (e) => { e.preventDefault(); submit(text.value.trim()); });
  $("#bar").addEventListener("click", (e) => { if (e.target.closest(".btn") == null && e.target.tagName !== "TEXTAREA") text.focus(); });

  function complain(msg) {
    $("#err").textContent = msg;
    const bar = $("#bar"); bar.classList.remove("shake"); void bar.offsetWidth; bar.classList.add("shake");
  }

  async function submit(t, opts) {
    opts = opts || {};
    if (state.busy) return;
    if (!t && !state.files.length) return complain("Type what you want, or drop a file first.");
    state.busy = true; $("#go").disabled = true;
    try {
      await Promise.all(state.files.map((f) => f.done));
      const bad = state.files.filter((f) => f.state === "err");
      if (bad.length) { state.busy = false; $("#go").disabled = false; return complain(bad[0].name + ": " + bad[0].err + ". Remove it or fix it, then try again."); }
      const body = { text: t, uploads: state.files.map((f) => f.id), budget_s: +$("#budget").value, follow: false };
      let r, j = {};
      try { r = await fetch("/api/run", { method: "POST", headers: { ...HDR, "Content-Type": "application/json" }, body: JSON.stringify(body) }); j = await r.json(); }
      catch (e) { throw new Error("Cannot reach the local server."); }
      if (!r.ok) throw new Error(j.error || "The server refused the request.");
      state.lastText = t; state.job = j.job;
      if (opts.noEat || $("#stage").hidden) show("stage");
      const eating = opts.noEat ? Promise.resolve() : eatStage();
      await eating;
      startLoader();
      const res = await poll(j.job);
      stopLoader();
      render(res);
    } catch (e) {
      state.busy = false; $("#go").disabled = false; stopLoader();
      if ($("#stage").hidden) { render({ state: "error", error: e.message }); } else complain(e.message);
      return;
    }
    state.busy = false; $("#go").disabled = false;
  }

  /* ------------------------------------------------------------------ the pac-man eats the stage ---------------------------------- */
  function eatStage() {
    const eatables = [...document.querySelectorAll("#stage .eat")];
    if (PX.reduced) { eatables.forEach((e) => (e.style.visibility = "hidden")); return Promise.resolve(); }
    const rects = eatables.map((e) => e.getBoundingClientRect());
    const top = Math.min(...rects.map((r) => r.top)), bottom = Math.max(...rects.map((r) => r.bottom));
    const want = Math.ceil(((bottom - top) + 80) / 15 / 4) * 4, cap = Math.floor((innerHeight * 0.86) / 15 / 4) * 4;
    const cell = Math.max(12, Math.min(want, cap)), D = cell * 15;                  // big enough to eat the stage, never taller than the window
    const cv = $("#fx"), ctx = cv.getContext("2d");
    cv.width = innerWidth; cv.height = innerHeight; ctx.imageSmoothingEnabled = false;
    const y = Math.round((top + bottom) / 2 - D / 2), vw = innerWidth, dur = Math.max(1500, Math.min(2800, (vw + 2 * D) / 0.75)), t0 = performance.now();
    document.body.classList.add("eating");
    return new Promise((resolve) => {
      (function frame(now) {
        const t = Math.min(1, (now - t0) / dur), ease = t < 0.15 ? t * t / 0.3 : t - 0.075;       // a short run-up, then steady
        const x = Math.round((-D + (vw + 2 * D) * Math.min(1, ease / 0.925)) / cell) * cell;
        ctx.clearRect(0, 0, cv.width, cv.height);
        PX.drawPac(ctx, x, y, 15, cell, Math.floor((now - t0) / 90));
        const tip = x + D - cell;                                              // the mouth's front edge
        eatables.forEach((el, i) => {
          const r = rects[i], eaten = Math.max(0, Math.min(r.width, Math.floor((tip - r.left) / 4) * 4));
          if (eaten >= r.width) el.style.visibility = "hidden"; else if (eaten > 0) el.style.clipPath = "inset(0 0 0 " + eaten + "px)";
        });
        if (t < 1) requestAnimationFrame(frame); else { ctx.clearRect(0, 0, cv.width, cv.height); document.body.classList.remove("eating"); resolve(); }
      })(t0);
    });
  }
  function restoreStage() {
    document.querySelectorAll("#stage .eat").forEach((e) => { e.style.visibility = ""; e.style.clipPath = ""; });
  }

  /* ------------------------------------------------------------------ loader ------------------------------------------------------ */
  const HINTS = ["The first request after starting loads each model onto the GPU. That can take a minute.", "Each step is checked before the next one starts.",
    "If a check fails, the step is tried again with a stronger setting.", "Everything here runs on this computer. Nothing is sent anywhere."];
  const PIPE = [["file", "READ"], ["chip", "PLAN"], ["eye", "RUN"], ["check", "CHECK"], ["text", "ANSWER"]];
  function startLoader() {
    show("loader");
    const pipe = $("#pipe"), seg = $("#seg"); pipe.replaceChildren(); seg.replaceChildren();
    const nodes = PIPE.map(([ic, label]) => { const li = h("li", { class: "pn" }, h("span", { "data-icon": ic, "data-size": "4" }), h("b", { class: "disp" }, label)); pipe.append(li); return li; });
    PX.mountIcons(pipe);
    const blocks = Array.from({ length: 24 }, () => { const i = h("i"); seg.append(i); return i; });
    let tick = 0; const t0 = performance.now(); $("#lhint").textContent = HINTS[0];
    const paint = () => {
      const lit = Math.floor(tick / 9) % (nodes.length + 1);
      nodes.forEach((n, k) => n.classList.toggle("on", k < lit)); nodes.forEach((n, k) => n.classList.toggle("now", k === lit));
      blocks.forEach((b, k) => b.classList.toggle("on", ((k - tick) % blocks.length + blocks.length) % blocks.length < 5));
    };
    paint();
    state.loaderTimer = setInterval(() => {
      const secs = (performance.now() - t0) / 1000;
      $("#clock").textContent = clock(secs); $("#lhint").textContent = HINTS[Math.floor(secs / 7) % HINTS.length];
      if (PX.reduced) return; tick++; paint();
    }, 80);
  }
  function stopLoader() { clearInterval(state.loaderTimer); state.loaderTimer = null; }
  async function poll(job) {
    for (;;) {
      await sleep(600);
      let v; try { v = await (await fetch("/api/job/" + job)).json(); } catch (e) { throw new Error("Lost contact with the local server."); }
      if (v.error && v.state === undefined) throw new Error(v.error);
      if (v.state !== "running") return v;
    }
  }

  /* ------------------------------------------------------------------ result ------------------------------------------------------ */
  function typeInto(el, str) {
    if (PX.reduced || str.length > 1500) { el.textContent = str; return; }
    let i = 0; el.classList.add("caret");
    (function tick() { i = Math.min(str.length, i + 3); el.textContent = str.slice(0, i); if (i < str.length) setTimeout(tick, 14); else el.classList.remove("caret"); })();
  }
  function audioPlayer(o) {
    const a = h("audio", { src: o.url, preload: "metadata" }), eq = h("div", { class: "eq", "aria-hidden": "true" }, ...Array.from({ length: 8 }, () => h("i")));
    const btn = h("button", { class: "btn play", type: "button" }, "PLAY"), scrub = h("input", { class: "scrub", type: "range", min: 0, max: 1000, value: 0, "aria-label": "Seek" }), time = h("span", { class: "time" }, "00:00");
    const upd = () => { const d = a.duration || 0; scrub.value = d ? Math.round((a.currentTime / d) * 1000) : 0; time.textContent = clock(a.currentTime) + " / " + clock(d); };
    btn.addEventListener("click", () => (a.paused ? a.play() : a.pause()));
    a.addEventListener("play", () => { btn.textContent = "PAUSE"; eq.classList.add("on"); }); a.addEventListener("pause", () => { btn.textContent = "PLAY"; eq.classList.remove("on"); });
    a.addEventListener("ended", () => { btn.textContent = "PLAY"; eq.classList.remove("on"); }); a.addEventListener("timeupdate", upd); a.addEventListener("loadedmetadata", upd);
    scrub.addEventListener("input", () => { if (a.duration) a.currentTime = (scrub.value / 1000) * a.duration; });
    return h("div", { class: "out audio step-in" }, eq, h("div", { class: "player" }, btn, scrub, time), a, saveRow(o));
  }
  function saveRow(o) { return h("div", { class: "tools" }, h("a", { class: "btn ghost small", href: o.url + "?download=1", download: o.name }, "SAVE FILE")); }
  function renderOutput(o) {
    if (o.kind === "text") {
      const ans = h("div", { class: "ans " + (o.text.length <= 140 && !o.text.includes("\n") ? "big" : "small") });
      const box = h("div", { class: "out text step-in" }, ans, h("div", { class: "tools" }, h("button", { class: "btn ghost small", type: "button", onclick: (e) => { navigator.clipboard && navigator.clipboard.writeText(o.text); e.target.textContent = "COPIED"; } }, "COPY")));
      typeInto(ans, o.text || "(empty)"); return box;
    }
    if (o.kind === "audio") return audioPlayer(o);
    if (o.kind === "image") return h("div", { class: "out step-in" }, h("div", { class: "imgwrap" }, h("img", { src: o.url, alt: "Result picture" })), o.note ? h("p", { class: "note" }, o.note) : null, saveRow(o));
    if (o.kind === "video") return h("div", { class: "out step-in" }, h("video", { src: o.url, controls: true }), o.note ? h("p", { class: "note" }, o.note) : null, saveRow(o));
    return h("div", { class: "out step-in" }, h("p", {}, o.name), saveRow(o));
  }
  function notice(cls, title, ...kids) { return h("div", { class: "notice " + cls }, h("h3", {}, title), ...kids); }

  function render(v) {
    show("result");
    const n = $("#notice"), outs = $("#outputs"), ex = $("#extras"), more = $("#more");
    n.replaceChildren(); outs.replaceChildren(); ex.replaceChildren(); more.replaceChildren(); more.hidden = true; $("#moreBtn").hidden = false; $("#moreBtn").setAttribute("aria-expanded", "false");
    if (v.state === "error") { n.append(notice("error", "SOMETHING BROKE", h("p", {}, v.error || "Unknown error"), h("p", { class: "dim" }, "Details are in the terminal where the server is running."))); $("#moreBtn").hidden = true; return; }
    const r = v.result;
    if (r.proposal) {
      n.append(notice("info", "A FILE CONTAINS AN INSTRUCTION", h("p", {}, "You typed nothing, and “" + r.proposal.source + "” says:"), h("blockquote", {}, r.proposal.instruction),
        h("p", {}, "Nothing was run. Files are treated as data, so you decide."),
        h("div", { class: "tools" }, h("button", { class: "btn pink small", type: "button", onclick: () => submit(r.proposal.instruction, { noEat: true }) }, "RUN THIS INSTRUCTION"))));
    } else if (!r.ok) {
      n.append(notice(r.status === "error" ? "error" : "", r.status === "error" ? "COULD NOT FINISH" : "CANNOT DO THAT", h("p", {}, r.message),
        r.can_do.length ? h("ul", {}, ...r.can_do.slice(0, 14).map((s) => h("li", {}, s))) : null));
    }
    const refused = r.files.filter((f) => !f.ok);
    if (refused.length) n.append(notice("", refused.length === 1 ? "1 FILE REFUSED" : refused.length + " FILES REFUSED", h("ul", {}, ...refused.map((f) => h("li", {}, f.name + ": " + f.reason)))));
    if (r.flags.length) n.append(notice("info", "TEXT IN YOUR FILES TRIED TO GIVE ORDERS", h("ul", {}, ...r.flags.map((s) => h("li", {}, s)))));
    r.outputs.forEach((o) => outs.append(renderOutput(o)));
    r.caveats.forEach((c) => ex.append(h("p", {}, "▶ " + c)));
    if (r.metrics.low_confidence && r.metrics.low_confidence.length) ex.append(h("p", {}, "▶ Best attempt kept, below the confidence bar: " + r.metrics.low_confidence.join(", ") + "."));
    buildMore(more, r);
    if (r.ok) $("#moreBtn").textContent = "DETAILS" + (r.metrics.latency_s != null ? "  " + r.metrics.latency_s.toFixed(1) + " S" : "");
  }
  /* ------------------------------------------------------------------ the plan as a graph ------------------------------------------ */
  const SVGNS = "http://www.w3.org/2000/svg";
  const sv = (tag, attrs, ...kids) => { const e = document.createElementNS(SVGNS, tag); Object.entries(attrs || {}).forEach(([k, v]) => e.setAttribute(k, v)); kids.forEach((c) => e.append(c)); return e; };
  const STATUS_COL = { passed: "#00f0ff", low_confidence: "#ffb347", failed: "#ff3b3b", skipped: "#50507e", "": "#9a9ac4" };
  const q4 = (n) => Math.round(n / 4) * 4;
  function drawGraph(g) {
    const W = 192, H = 64, GX = 56, GY = 24, PAD = 12, byId = new Map(g.nodes.map((n) => [n.id, n]));
    const inc = new Map(g.nodes.map((n) => [n.id, []])); g.edges.forEach(([a, b]) => { if (inc.has(b) && byId.has(a)) inc.get(b).push(a); });
    const depth = new Map();
    const dep = (id, seen) => { if (depth.has(id)) return depth.get(id); if (seen.has(id)) return 0; seen.add(id); const d = Math.max(-1, ...inc.get(id).map((p) => dep(p, seen))) + 1; depth.set(id, d); return d; };
    g.nodes.forEach((n) => dep(n.id, new Set()));
    const cols = []; g.nodes.forEach((n) => { const d = depth.get(n.id); (cols[d] = cols[d] || []).push(n); });
    const rows = Math.max(...cols.map((c) => c.length)), width = cols.length * W + (cols.length - 1) * GX + 2 * PAD, height = rows * H + (rows - 1) * GY + 2 * PAD;
    const pos = new Map();
    cols.forEach((c, ci) => { const top = PAD + ((rows - c.length) * (H + GY)) / 2; c.forEach((n, ri) => pos.set(n.id, { x: PAD + ci * (W + GX), y: q4(top + ri * (H + GY)) })); });
    const svg = sv("svg", { class: "gsvg", width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "shape-rendering": "crispEdges",
      "aria-label": "Plan graph: " + g.nodes.filter((n) => n.kind === "tool").map((n) => n.label).join(", ") });
    g.edges.forEach(([a, b]) => {
      const pa = pos.get(a), pb = pos.get(b); if (!pa || !pb) return;
      const x1 = pa.x + W, y1 = pa.y + H / 2, x2 = pb.x, y2 = pb.y + H / 2, xm = q4(x2 - GX / 2);
      svg.append(sv("path", { d: `M${x1} ${y1} H${xm} V${y2} H${x2 - 8}`, fill: "none", stroke: "#50507e", "stroke-width": 4 }), sv("rect", { x: x2 - 10, y: y2 - 6, width: 10, height: 12, fill: "#9a9ac4" }));
    });
    g.nodes.forEach((n) => {
      const { x, y } = pos.get(n.id), col = n.kind === "file" ? "#50507e" : (STATUS_COL[n.status] || STATUS_COL[""]);
      if (n.out) svg.append(sv("rect", { x: x - 8, y: y - 8, width: W + 16, height: H + 16, fill: "none", stroke: col, "stroke-width": 4 }));
      svg.append(sv("rect", { x, y, width: W, height: H, fill: "#05051a", stroke: col, "stroke-width": 4 }));
      const clip = (t) => (t.length > 22 ? t.slice(0, 21) + "…" : t);
      const t1 = sv("text", { x: x + 12, y: y + 28 }); t1.textContent = clip(n.label);
      const sub = n.kind === "file" ? "file" : [n.ms != null ? n.ms + " ms" : "", n.score != null ? "score " + n.score : "", n.tries > 1 ? n.tries + " tries" : ""].filter(Boolean).join(" · ") || "planned";
      const t2 = sv("text", { x: x + 12, y: y + 50, class: "sub" }); t2.textContent = clip(sub);
      svg.append(t1, t2);
    });
    return h("div", { class: "graphwrap" }, svg);
  }
  const GRAPH_KEY = "Blue = passed · orange = kept below the confidence bar · red = failed · double border = final output · “2 tries” = it was retried (for a picture edit: the check was not satisfied, so it was sharpened and made again).";

  function compareTable(r, f) {
    const routedAns = r.outputs.filter((o) => o.kind === "text").map((o) => o.text).join("\n") || "(" + r.outputs.map((o) => o.kind).join(", ") + ")";
    const rw = r.metrics.wall_s != null ? r.metrics.wall_s : r.metrics.latency_s, line = (a, b, c) => h("tr", {}, h("th", {}, a), h("td", { "data-col": "NEUROROUTE" }, b), h("td", { "data-col": "FIXED PIPELINE" }, c));
    const verdict = !f.ok ? "The fixed pipeline did not finish: " + (f.errors[0] || "a stage failed") + "."
      : rw == null ? "" : rw <= f.wall_s ? "Routed: " + rw.toFixed(1) + " s. Fixed pipeline: " + f.wall_s.toFixed(1) + " s. The routed run took " + Math.round(rw / f.wall_s * 100) + "% of the time."
      : "Routed: " + rw.toFixed(1) + " s. Fixed pipeline: " + f.wall_s.toFixed(1) + " s. This time the fixed pipeline was faster.";
    return h("div", {},
      h("p", { class: "verdict" }, verdict),
      h("div", { class: "tablewrap" }, h("table", { class: "cmp" }, h("tr", { class: "hd" }, h("th", {}, ""), h("th", {}, "NEUROROUTE"), h("th", {}, "FIXED PIPELINE")),
        line("time, whole request", rw != null ? rw.toFixed(1) + " s" : "", f.wall_s.toFixed(1) + " s"),
        line("GPU time", r.metrics.gpu_s != null ? r.metrics.gpu_s.toFixed(1) + " s" : "", f.gpu_s.toFixed(1) + " s"),
        line("stages run", String(r.metrics.steps != null ? r.metrics.steps : r.steps.length), String(f.steps)),
        line("tools", r.steps.map((s) => s.tool).join(" → "), f.tools.join(" → ")),
        line("answer", routedAns.slice(0, 500), f.answer.slice(0, 500) || "(none)"))),
      h("h4", {}, "THE FIXED PIPELINE'S GRAPH"), f.graph.nodes.length ? drawGraph(f.graph) : null,
      h("p", { class: "dim" }, "One run is an anecdote. The fixed pipeline's time includes loading the large model if it was not already loaded. The evidence is the 16-task comparison on the landing page."));
  }
  function compareBox(r) {
    const box = h("div", {});
    if (!r.compare || !r.compare.ok) { box.append(h("p", { class: "dim" }, (r.compare && r.compare.why) || "Not available for this request.")); return box; }
    const out = h("div", {}), btn = h("button", { class: "btn ghost small", type: "button" }, "RUN THE FIXED PIPELINE ON THE SAME INPUT");
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      out.replaceChildren(h("p", { class: "dim" }, "Running the fixed pipeline: every stage, always the large model, no retries. It may need to load the large model, which can take a minute…"));
      try {
        const res = await fetch("/api/compare", { method: "POST", headers: { ...HDR, "Content-Type": "application/json" }, body: JSON.stringify({ job: state.job }) });
        const jj = await res.json(); if (!res.ok) throw new Error(jj.error || "The server refused.");
        for (;;) {
          await sleep(800); const v = await (await fetch("/api/job/" + state.job)).json(), c = v.compare;
          if (!c || c.state === "running") continue; if (c.state === "error") throw new Error(c.error);
          out.replaceChildren(compareTable(r, c.result)); break;
        }
      } catch (e) { out.replaceChildren(h("p", { class: "bad" }, e.message)); btn.disabled = false; }
    });
    box.append(btn, out); return box;
  }

  function buildMore(box, r) {
    const m = r.metrics, rows = [];
    rows.push(h("h4", {}, "SUMMARY"), h("p", {}, r.planner));
    if (r.understanding) rows.push(h("p", { class: "dim" }, "Understood as: " + r.understanding));
    if (m.latency_s != null) rows.push(h("p", {}, "Time " + m.latency_s.toFixed(1) + " s · GPU time " + m.gpu_s.toFixed(1) + " s · " + m.steps + " step" + (m.steps === 1 ? "" : "s") + " · " + m.escalations + " escalation" + (m.escalations === 1 ? "" : "s")));
    if (r.graph && r.graph.nodes.length) rows.push(h("h4", {}, "MODEL / TOOL GRAPH"), drawGraph(r.graph), h("p", { class: "dim" }, GRAPH_KEY));
    if (r.steps.length) rows.push(h("h4", {}, "THE PLAN IN WORDS"), ...r.steps.map((s) => h("p", {}, s.n + ". " + s.tool + ": " + s.what + (s.from.length ? "  (from " + s.from.join(", ") + ")" : "") + (s.params ? "  [" + s.params + "]" : ""))));
    if (r.edit_rounds && r.edit_rounds.length) {
      rows.push(h("h4", {}, "THE PICTURE CHECK, ROUND BY ROUND"), h("p", { class: "dim" }, "Each round: the editor makes the picture, then a vision model compares it with the original. If it does not see the change asked for, its fix hint is added to the instruction and the picture is made again from the original. It stops when the check is satisfied, after the round limit, or when the time budget runs out. The checking model is small and can be wrong in either direction."),
        ...r.edit_rounds.flatMap((x) => [
          h("p", { class: x.check === "ok" || x.check === "unchecked" ? "good" : "warn" }, "Round " + x.n + " · " + (x.check === "ok" ? "check satisfied" : x.check === "not as asked" ? "check NOT satisfied" : x.check === "pixels only" ? "barely changed (pixel check)" : x.check === "unsure" ? "check unsure" : "not checked by a model") + " · " + (x.ms != null ? (x.ms / 1000).toFixed(1) + " s" : "") + " · score " + x.score),
          h("p", { class: "dim" }, "told the editor: " + x.instruction),
          x.critic ? h("pre", {}, x.critic) : null,
          x.fix ? h("p", { class: "dim" }, "fix added for the next round: " + x.fix) : null].filter(Boolean)));
    }
    if (r.step_rows.length) {
      const cols = ["node", "tool", "status", "variant", "score", "latency ms", "why it stopped"];
      rows.push(h("h4", {}, "WHAT EACH STEP DID"), h("div", { class: "tablewrap" }, h("table", {}, h("tr", {}, cols.map((c) => h("th", {}, c))),
        ...r.step_rows.map((x) => h("tr", {}, cols.map((c) => h("td", { class: c === "status" ? (x[c] === "passed" ? "good" : x[c] === "failed" ? "bad" : "warn") : c === "latency ms" ? "num" : "" }, String(x[c] == null ? "" : x[c]))))))));
    }
    if (r.seen.length) rows.push(h("h4", {}, "WHAT WAS SEEN IN THE FILES FIRST"), ...r.seen.flatMap((s) => [h("p", {}, s.file + ": " + s.what), h("pre", {}, s.text)]));
    if (r.files.length) rows.push(h("h4", {}, "FILES"), ...r.files.map((f) => h("p", { class: f.ok ? "good" : "bad" }, (f.ok ? "✓ " : "✗ ") + f.name + (f.ok ? "  " + f.kind + ", " + fmtSize(f.size) : "  " + f.reason))));
    if (r.notes.length) rows.push(h("h4", {}, "NOTES"), ...r.notes.map((s) => h("p", { class: "dim" }, s)));
    if (r.ok) rows.push(h("h4", {}, "COMPARE WITH A FIXED PIPELINE"), compareBox(r));
    box.append(...rows);
  }
  $("#moreBtn").addEventListener("click", () => { const b = $("#more"); b.hidden = !b.hidden; $("#moreBtn").setAttribute("aria-expanded", String(!b.hidden)); if (!b.hidden) b.scrollIntoView({ block: "nearest" }); });

  function back(keep) {
    restoreStage(); show("stage");
    if (!keep) { state.files.forEach((f) => f.xhr && f.state === "up" && f.xhr.abort()); state.files = []; text.value = ""; grow(); renderChips(); }
    $("#err").textContent = ""; $("#stage").classList.remove("step-in"); void $("#stage").offsetWidth; $("#stage").classList.add("step-in"); text.focus();
  }
  $("#again").addEventListener("click", () => back(false));
  $("#edit").addEventListener("click", () => back(true));

  PX.mountIcons(); health(); setInterval(health, 20000); text.focus();
})();