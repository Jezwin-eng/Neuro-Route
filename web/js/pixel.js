/* Pixel sprites and tiny helpers shared by both pages. No libraries. Everything is drawn from grids, so it stays crisp at any scale. */
(function () {
  "use strict";
  const PX = {};
  PX.reduced = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  PX.C = { yellow: "#ffe100", maze: "#2a2aff", cyan: "#00f0ff", pink: "#ff9ee8", red: "#ff3b3b", orange: "#ffb347", white: "#f2f2ff", black: "#000", grey: "#50507e" };

  /* ---- pac-man: a circle on an n x n grid with a wedge cut out of the front; mouth is the half-angle in degrees ---- */
  const pacCache = {};
  PX.pacGrid = function (n, mouth) {
    const key = n + ":" + mouth;
    if (pacCache[key]) return pacCache[key];
    const c = (n - 1) / 2, r = n / 2 - 0.15, g = [];
    for (let y = 0; y < n; y++) {
      const row = [];
      for (let x = 0; x < n; x++) {
        const dx = x - c, dy = y - c, d = Math.hypot(dx, dy), a = Math.abs(Math.atan2(dy, dx) * 180 / Math.PI);
        row.push(d <= r && !(dx > 0 && a < mouth));
      }
      g.push(row);
    }
    return (pacCache[key] = g);
  };
  PX.MOUTH = [0, 30, 56, 30];                       // chomp cycle: closed, half, wide, half (half-angles in degrees)
  PX.drawPac = function (ctx, x, y, n, cell, frame, color) {
    const g = PX.pacGrid(n, PX.MOUTH[frame % 4]);
    ctx.fillStyle = color || PX.C.yellow;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) if (g[j][i]) ctx.fillRect(x + i * cell, y + j * cell, cell, cell);
    ctx.fillStyle = "#000";                           // the eye
    ctx.fillRect(x + Math.round(n * 0.55) * cell, y + Math.round(n * 0.2) * cell, cell, cell);
  };

  /* ---- ghost: 14 x 14, X body, W eye white, B pupil. Two foot frames. ---- */
  const BODY = ["....XXXXXX....", "..XXXXXXXXXX..", ".XXXXXXXXXXXX.", ".XXWWXXXXWWXX.", "XXWWWWXXWWWWXX", "XXWWBBXXWWBBXX",
    "XXWWBBXXWWBBXX", "XXXWWXXXXWWXXX", "XXXXXXXXXXXXXX", "XXXXXXXXXXXXXX", "XXXXXXXXXXXXXX", "XXXXXXXXXXXXXX"];
  const FEET = [["XXX..XXXX..XXX", "XX....XX....XX"], ["XX.XXXXXXXX.XX", "X...XXXXXX...X"]];
  PX.drawGhost = function (ctx, x, y, cell, frame, color, scared) {
    const rows = BODY.concat(FEET[frame % 2]);
    for (let j = 0; j < rows.length; j++) for (let i = 0; i < 14; i++) {
      const ch = rows[j][i];
      if (ch === ".") continue;
      ctx.fillStyle = scared ? (ch === "X" ? "#2a2aff" : ch === "W" ? "#ffe0e0" : "#ff3b3b") : ch === "X" ? color : ch === "W" ? "#fff" : "#1a1aff";
      ctx.fillRect(x + i * cell, y + j * cell, cell, cell);
    }
  };

  /* ---- 8 x 8 icons, drawn as inline SVG (currentColor) ---- */
  const ICONS = {
    mic: ["...##...", "..####..", "..####..", "#.####.#", "#.####.#", ".#.##.#.", "...##...", "..####.."],
    eye: ["........", "..####..", ".#....#.", "#..##..#", "#..##..#", ".#....#.", "..####..", "........"],
    speaker: ["....#...", "...##.#.", "#####..#", "#####.#.", "#####..#", "...##.#.", "....#...", "........"],
    doc: [".####...", ".#..##..", ".#..###.", ".#....#.", ".#.##.#.", ".#....#.", ".######.", "........"],
    film: ["########", "#.#..#.#", "########", "#......#", "#......#", "########", "#.#..#.#", "########"],
    wand: ["....#.#.", ".....#..", "....#.#.", "...##...", "..##....", ".##.....", "##......", "#......."],
    chip: [".#.##.#.", "########", ".#....#.", "##.##.##", "##.##.##", ".#....#.", "########", ".#.##.#."],
    shield: ["########", "#......#", "#......#", "#......#", ".#....#.", "..#..#..", "...##...", "........"],
    lock: ["..####..", ".#....#.", ".#....#.", "########", "########", "###..###", "########", "########"],
    bolt: ["....##..", "...##...", "..##....", ".######.", "...##...", "..##....", ".##.....", ".#......"],
    home: ["...##...", "..####..", ".######.", "########", ".#....#.", ".#.##.#.", ".#.##.#.", ".######."],
    image: ["########", "#...#..#", "#..###.#", "#...#.##", "#.##..##", "#####.##", "#.....##", "########"],
    text: ["########", "........", "######..", "........", "########", "........", "####....", "........"],
    pencil: ["......##", ".....###", "....###.", "...###..", "..###...", ".###....", "####....", "###....."],
    merge: ["#......#", "##....##", ".##..##.", "..####..", "...##...", "...##...", "...##...", "...##..."],
    drop: ["...##...", "...##...", "...##...", ".######.", "..####..", "...##...", "#......#", "########"],
    check: ["........", ".......#", "......##", "#....##.", "##..##..", ".####...", "..##....", "........"],
    cross: ["#......#", ".#....#.", "..#..#..", "...##...", "...##...", "..#..#..", ".#....#.", "#......#"],
    star: ["...##...", "...##...", "########", ".######.", "..####..", ".##..##.", ".#....#.", "........"],
    file: [".#####..", ".#...##.", ".#...###", ".#.....#", ".#.....#", ".#.....#", ".#.....#", ".#######"],
    arrow: ["...#....", "...##...", "########", "#######.", "########", "...##...", "...#....", "........"],
  };
  PX.icon = function (name, size) {
    const rows = ICONS[name] || ICONS.star, s = size || 4, ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 8 8"); svg.setAttribute("width", 8 * s); svg.setAttribute("height", 8 * s);
    svg.setAttribute("class", "px-icon"); svg.setAttribute("aria-hidden", "true"); svg.setAttribute("shape-rendering", "crispEdges");
    svg.setAttribute("fill", "currentColor");
    rows.forEach((row, y) => { let x = 0; while (x < 8) { if (row[x] === "#") { let x2 = x; while (x2 < 8 && row[x2] === "#") x2++;
      const r = document.createElementNS(ns, "rect"); r.setAttribute("x", x); r.setAttribute("y", y); r.setAttribute("width", x2 - x); r.setAttribute("height", 1); svg.appendChild(r); x = x2; } else x++; } });
    return svg;
  };
  PX.mountIcons = function (root) {
    (root || document).querySelectorAll("[data-icon]").forEach((el) => { if (!el.firstChild || !el.querySelector("svg")) el.prepend(PX.icon(el.dataset.icon, +el.dataset.size || 4)); });
  };

  /* ---- a canvas that fits its container: width a multiple of 8, no CSS scaling (so pixels stay square) ---- */
  PX.fit = function (canvas, maxW, h) {
    const w = Math.max(240, Math.min(maxW, (canvas.parentElement ? canvas.parentElement.clientWidth : innerWidth) - 8));
    canvas.width = Math.floor(w / 8) * 8; canvas.height = h; canvas.style.width = canvas.width + "px"; canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d"); ctx.imageSmoothingEnabled = false; return ctx;
  };

  /* ---- twinkling stars on a canvas that fills its box ---- */
  PX.stars = function (canvas, count) {
    const ctx = canvas.getContext("2d"); let W = 0, H = 0, stars = [];
    function size() { W = canvas.width = canvas.clientWidth; H = canvas.height = canvas.clientHeight; ctx.imageSmoothingEnabled = false;
      stars = Array.from({ length: count || 90 }, () => ({ x: Math.floor(Math.random() * W / 4) * 4, y: Math.floor(Math.random() * H / 4) * 4, p: Math.random() * 6, s: Math.random() < 0.15 ? 8 : 4 })); draw(0); }
    function draw(t) { ctx.clearRect(0, 0, W, H); stars.forEach((s) => { const on = Math.floor(t / 400 + s.p) % 4; if (on === 0) return;
      ctx.fillStyle = on === 1 ? "#50507e" : on === 2 ? "#9a9ac4" : "#f2f2ff"; ctx.fillRect(s.x, s.y, s.s, s.s); }); }
    size(); addEventListener("resize", size);
    if (!PX.reduced) (function loop(t) { draw(t); setTimeout(() => requestAnimationFrame(loop), 120); })(0);
  };

  /* ---- the chase strip: dots, a power pellet, pac-man eating left to right with two ghosts behind him ---- */
  PX.chase = function (canvas, opts) {
    opts = opts || {}; const cell = opts.cell || 4, n = 13, H = canvas.height; let ctx = canvas.getContext("2d"), W = canvas.width, x = -n * cell, frame = 0, tick = 0;
    const pacY = Math.round((H - n * cell) / 2), gap = 28 * cell / 4;
    function draw() {
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = PX.C.maze; ctx.fillRect(0, 0, W, 4); ctx.fillRect(0, H - 4, W, 4);
      for (let dx = 24; dx < W - 24; dx += 32) { if (dx > x + n * cell / 2) { ctx.fillStyle = PX.C.white; ctx.fillRect(dx, H / 2 - 2, 4, 4); } }
      if (W - 40 > x + n * cell / 2 && Math.floor(tick / 6) % 2 === 0) { ctx.fillStyle = PX.C.white; ctx.fillRect(W - 44, H / 2 - 8, 16, 16); }
      PX.drawGhost(ctx, x - gap - 14 * cell, pacY - cell, cell * 0.95, frame, PX.C.red);
      PX.drawGhost(ctx, x - gap * 2 - 28 * cell, pacY - cell, cell * 0.95, frame + 1, PX.C.pink);
      PX.drawPac(ctx, x, pacY, n, cell, frame);
    }
    function step() { x += 8; tick++; if (tick % 2 === 0) frame++; if (x > W + 60 * cell) { x = -n * cell; } draw(); }
    PX.sizeChase = function () { ctx = canvas.getContext("2d"); W = canvas.width; ctx.imageSmoothingEnabled = false; draw(); };
    ctx.imageSmoothingEnabled = false; draw();
    if (!PX.reduced) setInterval(step, 66);
  };

  window.PX = PX;
})();