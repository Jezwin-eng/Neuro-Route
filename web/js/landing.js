/* Landing page: hero diagram, the fixed-vs-routed demo, the charts and the count-up. No libraries, no network. */
(function () {
  "use strict";
  const $ = (s, r) => (r || document).querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  PX.mountIcons();

  /* ---- hero diagram: a light steps along input > plan > run > check > answer ---- */
  (function () {
    const nodes = [...document.querySelectorAll("#diagram .dn")]; let i = 0;
    if (PX.reduced) { nodes.forEach((n) => n.classList.add("on")); return; }
    setInterval(() => { i = (i + 1) % (nodes.length + 1); nodes.forEach((n, k) => n.classList.toggle("on", k < i || (i === 0 && k === 0))); }, 700);
  })();

  /* ---- the demo. Plans follow what the rule planner and the fixed baseline really build (rules.py, baseline.py).
          The seconds are the measured averages per kind of task, not a prediction for any one request. ---- */
  const SCENES = [
    { tab: "Video", req: "What is said in this video?", icon: "film",
      routed: ["extract_audio", "transcribe"],
      fixed: ["extract_audio", "transcribe", "video_contact_sheet", "describe_image", "ocr_image", "answer_text|big"],
      rc: "avg 1.6 s", fc: "avg 11.1 s",
      why: "The question is about speech, so only the sound is read. The fixed pipeline also looks at the frames and reads any text in them, then asks the large model." },
    { tab: "Image", req: "What does the sign in this photo say?", icon: "image",
      routed: ["describe_image"],
      fixed: ["describe_image", "ocr_image", "answer_text|big"],
      rc: "avg 3.3 s", fc: "avg 7.2 s",
      why: "One vision model answers the question straight away. The fixed pipeline runs the text reader on every picture and routes through the large model." },
    { tab: "Audio", req: "What does this recording say?", icon: "mic",
      routed: ["transcribe"],
      fixed: ["transcribe", "answer_text|big"],
      rc: "avg 2.3 s", fc: "avg 3.1 s",
      why: "Speech recognition already gives the answer. The fixed pipeline sends the transcript on to the large model anyway." },
    { tab: "Documents", req: "What are the key points of these documents?", icon: "doc",
      routed: ["extract_document", "answer_text"],
      fixed: ["extract_document", "answer_text|big"],
      rc: "avg 2.0 s", fc: "avg 2.0 s",
      why: "No gain here and we do not pretend otherwise: for plain documents both systems do the same work, and took the same time." },
    { tab: "Speak", req: 'Say "good morning" in a girl voice', icon: "speaker",
      routed: ["literal_text", "speak"],
      fixed: ["answer_text|no"],
      rc: "checked by listening back", fc: "cannot do this",
      why: "The fixed pipeline has no stage that makes sound. NeuroRoute plans a speech step, then transcribes its own audio to check the words came out right." },
  ];
  const picker = $("#picker");
  SCENES.forEach((s, i) => {
    const b = el("button", "", esc(s.tab)); b.type = "button"; b.setAttribute("role", "tab"); b.setAttribute("aria-selected", i === 0 ? "true" : "false");
    b.addEventListener("click", () => show(i)); picker.appendChild(b);
  });
  function chips(box, list) {
    box.innerHTML = "";
    list.forEach((t, i) => {
      const [name, flag] = t.split("|");
      if (i) box.appendChild(el("span", "arr", "&#9654;"));
      const c = el("span", "tc" + (flag ? " " + flag : ""), esc(name)); c.style.animationDelay = (i * 120) + "ms";
      if (flag === "big") c.title = "the large model answers"; box.appendChild(c);
    });
  }
  function show(i) {
    const s = SCENES[i];
    [...picker.children].forEach((b, k) => b.setAttribute("aria-selected", k === i ? "true" : "false"));
    $("#req").textContent = s.req; chips($("#laneRouted"), s.routed); chips($("#laneFixed"), s.fixed);
    $("#costRouted").textContent = s.rc; $("#costFixed").textContent = s.fc; $("#why").textContent = s.why;
  }
  show(0);

  /* ---- tools ---- */
  const TOOLS = [
    ["answer_text", "text", "Answers from text. The router picks a small, medium or large model, and adds retrieval only when needed."],
    ["combine", "merge", "Merges several texts into one description."],
    ["literal_text", "pencil", "Passes your exact words through, for example what to say aloud."],
    ["extract_document", "doc", "Reads PDF, DOCX and plain text files."],
    ["transcribe", "mic", "Speech to text (Whisper). The confidence score decides whether to retry."],
    ["describe_image", "eye", "A vision model describes a picture or answers a question about it."],
    ["ocr_image", "file", "Reads text in a picture. Can misread characters, and says so."],
    ["extract_audio", "speaker", "Pulls the sound track out of a video."],
    ["video_contact_sheet", "film", "Tiles evenly spaced frames of a video into one image."],
    ["speak", "speaker", "Text to speech (Kokoro). Checked by transcribing the clip again."],
    ["audio_effect", "drop", "Changes sound: deep robot voice, monkey, and so on."],
    ["generate_image", "wand", "Draws a picture from a sentence (SD-Turbo)."],
    ["edit_image", "wand", "Edits a picture from an instruction (FLUX.2 klein 4B). A vision model checks the result and retries, up to 3 times. It can be wrong, and the editor often cannot add new objects.", "beta"],
  ];
  const grid = $("#toolgrid");
  TOOLS.forEach(([n, ic, d, flag]) => {
    const li = el("li", "tool px cyan" + (flag ? " " + flag : "")); const i = el("span", "ic"); i.dataset.icon = ic; i.dataset.size = 4;
    li.append(i, el("h3", "disp", esc(n.toUpperCase().replace(/_/g, " "))));
    if (flag === "beta") li.append(el("span", "tag", "BETA · IN TESTING"));
    li.append(el("p", "", esc(d))); grid.appendChild(li);
  });
  const todo = el("li", "tool px todo"); const ti = el("span", "ic"); ti.dataset.icon = "cross"; ti.dataset.size = 4;
  todo.append(ti, el("h3", "disp", "ENHANCE IMAGE"), el("p", "", "Not built. If you ask for it, you get a clear \"cannot do that\", not a made-up result.")); grid.appendChild(todo);
  PX.mountIcons(grid);

  /* ---- charts ---- */
  const A = [["Video", 1.6, 11.1], ["Image", 3.3, 7.2], ["Audio", 2.3, 3.1], ["Text + docs", 2.0, 2.0], ["Two files", 14.4, 15.7]];
  const chartA = $("#chartA"), MAXH = 184, maxv = 15.7;
  A.forEach(([k, r, f]) => {
    const g = el("div", "grp"), pair = el("div", "pair");
    [["y", r], ["p", f]].forEach(([c, v]) => {
      const h = Math.max(8, Math.round(v / maxv * MAXH / 8) * 8);
      const b = el("div", "bar " + c); b.style.setProperty("--h", h + "px"); const lab = el("span", "", v.toFixed(1)); if (c === "p" && r === f) lab.style.marginBottom = "28px"; b.appendChild(lab); pair.appendChild(b);
    });
    g.append(pair, el("div", "glab", esc(k))); chartA.appendChild(g);
  });
  const B = [["NeuroRoute", 93.5, true], ["Fixed: RAG + large + verifier", 91.3], ["Always large", 80.4], ["Always medium", 76.1], ["Always small", 54.3]];
  const chartB = $("#chartB");
  B.forEach(([k, v, me]) => {
    const r = el("div", "hb" + (me ? " me" : "")), tr = el("div", "tr"), bar = el("i"); bar.style.setProperty("--w", "calc(" + v + "% - 72px)");
    tr.append(bar, el("b", "", v.toFixed(1) + "%")); r.append(el("div", "nm", esc(k)), tr); chartB.appendChild(r);
  });

  /* ---- count-up, and bars that grow, once they scroll into view ---- */
  function countUp(node) {
    const target = parseFloat(node.dataset.count), dec = +node.dataset.dec || 0, suf = node.dataset.suffix || "";
    const fmt = (v) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(dec) + suf;
    if (PX.reduced) { node.textContent = fmt(target); return; }
    const steps = 16; let k = 0; node.textContent = fmt(0);
    const t = setInterval(() => { k++; node.textContent = fmt(target * k / steps); if (k >= steps) clearInterval(t); }, 50);
  }
  const seen = new WeakSet();
  const reveal = (n) => { if (seen.has(n)) return; seen.add(n); if (n.dataset.count != null) countUp(n); else n.classList.add("in"); };
  const io = "IntersectionObserver" in window ? new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) reveal(e.target); }), { threshold: 0.2 }) : null;
  document.querySelectorAll("[data-count], .bars, .hbars").forEach((n) => {
    if (!io || n.getBoundingClientRect().top < innerHeight) { reveal(n); return; }
    if (n.dataset.count == null) n.classList.add("arm"); io.observe(n);
  });
  setTimeout(() => document.querySelectorAll(".arm:not(.in)").forEach((n) => n.classList.add("in")), 5000);   // never leave a chart empty (print, screenshots)
})();