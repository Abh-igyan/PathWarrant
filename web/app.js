const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const svg = (tag, attrs, text) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
};
const cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

let examples = [], current, version = "complete", removed = new Set(), live = false, turn = 0;

function drawGraph(r) {
  const g = $("graph");
  g.replaceChildren();
  const spots = [[20, 20], [440, 20], [20, 250], [440, 250]];
  const at = new Map(r.path.map((p, i) => [p.idx, spots[i]]));
  for (const e of r.edges) {
    const [ax, ay] = at.get(e.a), [bx, by] = at.get(e.b);
    const x1 = ax + 130, y1 = ay + 30, x2 = bx + 130, y2 = by + 30;
    g.append(svg("path", { d: `M${x1} ${y1}L${x2} ${y2}` }));
    // Labels sit nearer one end so the two diagonals do not collide.
    const t = ax !== bx && ay !== by ? 0.3 : 0.5;
    g.append(svg("text", { x: x1 + (x2 - x1) * t, y: y1 + (y2 - y1) * t - 7, "text-anchor": "middle", class: "via" }, cut(e.via[0].replace(/ s$/, ""), 20)));
  }
  r.path.forEach((p, i) => {
    const [x, y] = spots[i];
    g.append(svg("rect", { x, y, width: 260, height: 60, rx: 6, class: p.idx === r.source ? "src" : "" }));
    g.append(svg("text", { x: x + 14, y: y + 36 }, `${i + 1}. ${cut(p.title, 27)}`));
  });
}

function show(r, passages) {
  document.querySelector(".board").style.setProperty("--tone", r.answered ? "var(--yes)" : "var(--no)");
  const pct = (v) => `${Math.round(v * 100)}%`;
  const why = `Confidence that the evidence is complete: ${pct(r.confidence)} (needs ${pct(r.threshold)}).`;
  $("verdict").replaceChildren(
    el("strong", r.answered ? r.candidate : "Not enough evidence to answer"),
    el("span", r.answered ? why : `${why} Withheld guess: “${r.candidate}”.`),
    el("span", version === "broken"
      ? "A needed passage is missing from this version, so it should abstain."
      : removed.size
        ? `Correct answer with all evidence: ${current.answer}. If you removed a passage it needs, it should abstain.`
        : `Correct answer: ${current.answer}`),
  );
  drawGraph(r);
  $("path").replaceChildren(...r.path.map((p) => {
    const li = el("li");
    li.append(el("b", p.title + ". "), p.snippet);
    return li;
  }));
  const used = new Set(r.path.map((p) => p.idx));
  $("passages").replaceChildren(...passages.map((p) => {
    const gone = removed.has(p.idx);
    const li = el("li", undefined, gone ? "gone" : used.has(p.idx) ? "used" : "");
    li.append(el("span", p.title));
    if (live) {
      const b = el("button", gone ? "Restore" : "Remove");
      b.setAttribute("aria-label", `${b.textContent} ${p.title}`);
      b.onclick = () => { gone ? removed.delete(p.idx) : removed.add(p.idx); update(); };
      li.append(b);
    }
    return li;
  }));
}

async function update() {
  const mine = ++turn;
  const v = current.versions[version];
  $("question").textContent = current.question;
  for (const k of ["complete", "broken"]) $(k).setAttribute("aria-pressed", String(k === version));
  if (!removed.size) return show(v.result, v.passages);
  $("verdict").replaceChildren(el("span", "Checking the remaining evidence…"));
  try {
    const kept = v.passages.filter((p) => !removed.has(p.idx));
    const reply = await fetch("api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: current.question, passages: kept }),
    });
    if (!reply.ok) throw new Error(`server returned ${reply.status}`);
    const result = await reply.json();
    if (mine === turn) show(result, v.passages);
  } catch (err) {
    if (mine === turn) $("verdict").replaceChildren(el("span", `Could not check the evidence: ${err.message}. Restore a passage or reload.`));
  }
}

function bars(target, rows, low) {
  const x = (v) => `${Math.max(0, ((v - low) / (1 - low)) * 100)}%`;
  $(target).replaceChildren(...Object.entries(rows).map(([name, [value, a, b]]) => {
    const row = el("div", undefined, "bar"), track = el("div", undefined, "track");
    const fill = el("div", undefined, "fill"), ci = el("div", undefined, "ci");
    fill.style.width = x(value);
    ci.style.left = x(a);
    ci.style.width = `${((b - a) / (1 - low)) * 100}%`;
    track.append(fill, ci);
    row.append(el("span", name), track, el("b", value.toFixed(3)));
    return row;
  }));
}

async function start() {
  const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(u); return r.json(); };
  live = await get("api/health").then((r) => r.ok === true, () => false);
  const data = await get("examples.json");
  examples = data.examples;
  $("hint").textContent = live
    ? "Highlighted passages form the evidence path. Remove one to see the decision change."
    : "Highlighted passages form the evidence path. This hosted page replays results recorded from the trained models; run the app locally to remove passages yourself.";
  $("pick").replaceChildren(...examples.map((e, i) => { const o = el("option", `${e.hops} steps: ${e.question}`); o.value = i; return o; }));
  const choose = (i) => { current = examples[i]; removed.clear(); update(); };
  $("pick").onchange = (e) => choose(e.target.value);
  for (const k of ["complete", "broken"]) $(k).onclick = () => { version = k; removed.clear(); update(); };
  const m = data.metrics;
  $("scope").textContent = `${m.test_questions} questions, each in an answerable and an unanswerable version. Thin lines are 95% confidence intervals.`;
  bars("retrieval", Object.fromEntries(Object.entries(m.retrieval).map(([k, v]) => [k, [v["recall@4"], ...v.ci]])), 0);
  bars("gate", Object.fromEntries(Object.entries(m.gate).map(([k, v]) => [k, [v.auroc, ...v.ci]])), 0.5);
  // Open on a case that shows the idea; the list itself is a random draw, mistakes included.
  const first = Math.max(0, examples.findIndex((e) => e.showcase));
  $("pick").value = first;
  choose(first);
}
start().catch((e) => { $("question").textContent = `Could not load the demo data (${e.message}).`; });
