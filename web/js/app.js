/* The play page. Flow: attach files (uploaded as you add them) -> Enter -> a giant pac-man eats the stage -> loader -> only the result.
   All text from the server is put in the page with textContent, never as HTML. */
(function () {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s);
  const HDR = { "X-NeuroRoute": "1" };
  const EXAMPLES = ['Say "Hello world" in a girl voice', "What is the capital of France?", "Create an image of a lighthouse at night", "What is in this image? Read any text you can see."];
  const state = { files: [], busy: false, limits: { max_files: 20, max_file_mb: 200, max_upload_mb: 500 }, lastText: "", pollTimer: null, loaderTimer: null };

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
      state.lastText = t;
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
  function startLoader() {
    show("loader");
    const cv = $("#lcv"), ctx = PX.fit(cv, 720, 160), W = cv.width, cell = 6, n = 13, py = Math.round((160 - n * cell) / 2);
    let x = -n * cell, tick = 0; const t0 = performance.now(); $("#lhint").textContent = HINTS[0];
    function draw() {
      ctx.clearRect(0, 0, W, 160); ctx.fillStyle = PX.C.maze; ctx.fillRect(0, 0, W, 6); ctx.fillRect(0, 154, W, 6);
      for (let dx = 24; dx < W - 24; dx += 36) if (dx > x + 40) { ctx.fillStyle = PX.C.white; ctx.fillRect(dx, 78, 6, 6); }
      PX.drawGhost(ctx, x - 150, py - 6, 5.5, tick >> 1, PX.C.red); PX.drawGhost(ctx, x - 270, py - 6, 5.5, (tick >> 1) + 1, PX.C.pink);
      PX.drawPac(ctx, x, py, n, cell, tick >> 1);
    }
    draw();
    state.loaderTimer = setInterval(() => {
      const secs = (performance.now() - t0) / 1000;
      $("#clock").textContent = clock(secs); $("#lhint").textContent = HINTS[Math.floor(secs / 7) % HINTS.length];
      if (PX.reduced) return; tick++; x += 12; if (x > W + 40 * cell) x = -n * cell; draw();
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
  function buildMore(box, r) {
    const m = r.metrics, rows = [];
    rows.push(h("h4", {}, "SUMMARY"), h("p", {}, r.planner));
    if (r.understanding) rows.push(h("p", { class: "dim" }, "Understood as: " + r.understanding));
    if (m.latency_s != null) rows.push(h("p", {}, "Time " + m.latency_s.toFixed(1) + " s · GPU time " + m.gpu_s.toFixed(1) + " s · " + m.steps + " step" + (m.steps === 1 ? "" : "s") + " · " + m.escalations + " escalation" + (m.escalations === 1 ? "" : "s")));
    if (r.steps.length) rows.push(h("h4", {}, "THE PLAN"), ...r.steps.map((s) => h("p", {}, s.n + ". " + s.tool + ": " + s.what + (s.from.length ? "  (from " + s.from.join(", ") + ")" : "") + (s.params ? "  [" + s.params + "]" : ""))));
    if (r.step_rows.length) {
      const cols = ["node", "tool", "status", "variant", "score", "latency ms", "why it stopped"];
      rows.push(h("h4", {}, "WHAT EACH STEP DID"), h("div", { class: "tablewrap" }, h("table", {}, h("tr", {}, cols.map((c) => h("th", {}, c))),
        ...r.step_rows.map((x) => h("tr", {}, cols.map((c) => h("td", { class: c === "status" ? (x[c] === "passed" ? "good" : x[c] === "failed" ? "bad" : "warn") : c === "latency ms" ? "num" : "" }, String(x[c] == null ? "" : x[c]))))))));
    }
    if (r.seen.length) rows.push(h("h4", {}, "WHAT WAS SEEN IN THE FILES FIRST"), ...r.seen.flatMap((s) => [h("p", {}, s.file + ": " + s.what), h("pre", {}, s.text)]));
    if (r.files.length) rows.push(h("h4", {}, "FILES"), ...r.files.map((f) => h("p", { class: f.ok ? "good" : "bad" }, (f.ok ? "✓ " : "✗ ") + f.name + (f.ok ? "  " + f.kind + ", " + fmtSize(f.size) : "  " + f.reason))));
    if (r.notes.length) rows.push(h("h4", {}, "NOTES"), ...r.notes.map((s) => h("p", { class: "dim" }, s)));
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