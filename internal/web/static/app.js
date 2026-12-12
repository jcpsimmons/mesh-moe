// meshmog browser app. No build step, no dependencies: one transcript, one
// prompt, slash commands, and select menus, all fed by /api/state.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const log = $("log"), input = $("in"), box = $("box"), spin = $("spin"), slash = $("slash");
  const GiB = 1e9; // sizes are shown in decimal GB, like Hugging Face and disk labels

  let S = null;            // latest /api/state
  let prev = null;         // previous state, for change notices
  let menu = null;         // active select menu, if any
  let history = [];        // chat turns for the model
  let abort = null;        // in-flight generation
  let live = {};           // kind -> {el, render}: blocks that re-render on state changes
  let pendingRaid = null;  // catalog id to raid once its download finishes
  let typed = [], typedAt = -1;
  let onboarded = false;

  // ---------- small helpers ----------
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const num = (v) => Number(v || 0);
  const gb = (b, d = 1) => (num(b) / GiB).toFixed(num(b) / GiB >= 100 ? 0 : d) + " GB";
  const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const short = (id) => (id || "").slice(0, 9);
  const atBottom = () => window.innerHeight + window.scrollY >= document.body.scrollHeight - 80;
  const scroll = () => window.scrollTo(0, document.body.scrollHeight);

  function el(html, cls = "block") {
    const d = document.createElement("div");
    d.className = cls;
    d.innerHTML = html;
    return d;
  }
  function add(node) {
    const stick = atBottom();
    log.appendChild(node);
    if (stick) scroll();
    return node;
  }
  const rowHTML = (dot, body, dotCls = "") => `<div class="row"><span class="dot ${dotCls}">${dot}</span><div class="body">${body}</div></div>`;
  const outHTML = (body) => `<div class="out"><span class="elbow">⎿</span><div class="body">${body}</div></div>`;

  // say: an assistant-style line.  note: a dim system notice.
  const say = (html, dotCls = "") => add(el(rowHTML("⏺", html, dotCls)));
  const sayErr = (msg) => say(`<span class="red">${esc(msg)}</span>`, "err");
  const echo = (text) => add(el(esc(text), "block user"));

  // tool: "⏺ Name(args)" with an indented result, like a tool call.
  function tool(name, args, bodyHTML, dotCls = "ok") {
    return add(el(rowHTML("⏺", `<span class="tool"><b>${esc(name)}</b><span class="args">(${esc(args)})</span></span>`, dotCls) + outHTML(bodyHTML)));
  }
  // liveTool: a tool block that re-renders whenever state changes, until a
  // newer block of the same kind replaces it.
  function liveTool(kind, name, args, render) {
    const node = tool(name, args, "");
    const paint = () => {
      const r = render();
      node.querySelector(".out .body").innerHTML = r.html;
      node.querySelector(".dot").className = "dot " + (r.dot || "ok");
    };
    live[kind] = { paint };
    paint();
    return node;
  }

  async function api(path, body) {
    const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    const r = await fetch(path, opt);
    let j = null;
    try { j = await r.json(); } catch { /* empty */ }
    if (!r.ok) throw new Error((j && (j.error?.message || j.error)) || `${r.status} ${r.statusText}`);
    return j;
  }

  function table(head, rows) {
    const th = head.map((h) => `<th class="${h.cls || ""}">${esc(h.t)}</th>`).join("");
    const tr = rows.map((r) => "<tr>" + r.map((c, i) => `<td class="${head[i].cls || ""}">${c}</td>`).join("") + "</tr>").join("");
    return `<table class="t"><tr>${th}</tr>${tr}</table>`;
  }
  function bar(frac, width = 12) {
    const n = Math.max(0, Math.min(width, Math.round(frac * width)));
    return `<span class="bar"><span class="accent">${"█".repeat(n)}</span><span class="faint">${"░".repeat(width - n)}</span></span>`;
  }
  function copyBtn(text, label = "copy") {
    return `<button class="copy" data-copy="${esc(text)}">${label}</button>`;
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-copy]");
    if (b) {
      navigator.clipboard?.writeText(b.dataset.copy).then(() => {
        const t = b.textContent;
        b.textContent = "copied";
        setTimeout(() => (b.textContent = t), 1200);
      });
      return;
    }
    const c = e.target.closest("[data-cmd]");
    if (c) { e.preventDefault(); run(c.dataset.cmd); return; }
    if (!window.getSelection().toString() && !e.target.closest("input,button,a,.menu")) (menu?.input || input).focus();
  });
  const cmdLink = (cmd, label) => `<a href="#" data-cmd="${esc(cmd)}">${esc(label || cmd)}</a>`;

  // ---------- derived state ----------
  const me = () => S.members[0];
  const mates = () => S.members.slice(1);
  const onlineMates = () => mates().filter((m) => m.online && m.verified);
  const byPeer = (pid) => S.members.find((m) => m.member.peer_id === pid);
  const handleOf = (pid) => byPeer(pid)?.member.handle || short(pid);
  // The raid this machine can use: its own, else a clanmate's.
  function activeRaid() {
    if (S.raid) return { raid: S.raid, leader: me().member.handle, mine: true };
    if (S.remote_raid) return { raid: S.remote_raid.raid, leader: S.remote_raid.handle, mine: false };
    return null;
  }
  const raidUsable = () => { const a = activeRaid(); return a && (a.raid.state === "ready" || a.raid.state === "generating"); };

  // ---------- status line + spinner ----------
  const FRAMES = ["·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢"];
  let frame = 0, busyText = "", busySince = 0;
  function setBusy(text) {
    if (text && text !== busyText) busySince = busyText ? busySince : Date.now();
    if (!text) busySince = 0;
    busyText = text || "";
    box.classList.toggle("busy", !!abort);
    paintSpin();
  }
  function paintSpin() {
    if (!busyText) { spin.innerHTML = ""; return; }
    const secs = Math.max(0, Math.round((Date.now() - busySince) / 1000));
    const tail = abort ? `${secs}s · esc to interrupt` : `${secs}s`;
    spin.innerHTML = `${FRAMES[frame % FRAMES.length]} ${esc(busyText)}… <span class="dim">(${tail})</span>`;
  }
  setInterval(() => { frame++; paintSpin(); }, 120);

  function paintStatus() {
    if (!S) return;
    const parts = [];
    if (S.clan) {
      const on = 1 + onlineMates().length;
      parts.push(`${esc(S.clan.name)} ${on}/${S.members.length} online`);
      parts.push(`${gb(S.pooled, 0)} pooled`);
    } else parts.push("no clan");
    const a = activeRaid();
    if (a) {
      const r = a.raid;
      let t = `${esc(r.model_name)} ${esc(r.state)}`;
      if (num(r.tokens_per_sec) > 0) t += ` ${num(r.tokens_per_sec).toFixed(0)} tok/s`;
      parts.push(t);
    }
    if (S.pro) parts.push("pro");
    $("status").innerHTML = parts.join(" · ");
    document.title = S.clan ? `meshmog · ${S.clan.name}` : "meshmog";

    // Spinner mirrors background work when no generation is running.
    if (!abort) {
      const r = S.raid;
      const dl = (S.downloads || []).find((d) => d.state === "downloading" || d.state === "verifying");
      if (r && ["planning", "staging", "loading", "restarting"].includes(r.state)) setBusy(raidVerb(r));
      else if (dl) setBusy(`Downloading ${dl.file} ${pct(num(dl.done), num(dl.bytes))}%`);
      else setBusy("");
    }
  }
  function raidVerb(r) {
    return { planning: "Planning the split", staging: "Staging weights on clanmates", loading: "Loading the model", restarting: "Rebuilding the raid" }[r.state] || r.state;
  }

  // ---------- select menus ----------
  // ask({q, sub, options:[{label, hint, value, off}], text:true}) -> Promise<value|null>
  function ask(spec) {
    return new Promise((resolve) => {
      if (menu) menu.cancel();
      const node = document.createElement("div");
      node.className = "menu";
      let sel = Math.max(0, (spec.options || []).findIndex((o) => !o.off));
      const done = (v, label) => {
        if (menu?.node !== node) return;
        menu = null;
        node.className = "menu done";
        node.innerHTML = `<div class="q">${esc(spec.q)}</div><div class="dim">${v === null ? "cancelled" : "❯ " + esc(label)}</div>`;
        input.disabled = false;
        input.focus();
        resolve(v);
      };
      const paint = () => {
        let h = `<div class="q">${esc(spec.q)}</div>`;
        if (spec.sub) h += `<div class="sub">${spec.sub}</div>`;
        if (spec.text) {
          h += `<div class="opt sel"><span class="mark">❯</span><input class="line" spellcheck="false" autocomplete="off" placeholder="${esc(spec.placeholder || "")}" value="${esc(spec.value || "")}"></div>`;
          h += `<div class="foot">enter to confirm · esc to cancel</div>`;
        } else {
          spec.options.forEach((o, i) => {
            h += `<div class="opt ${i === sel ? "sel" : ""} ${o.off ? "off" : ""}" data-i="${i}"><span class="mark">${i === sel ? "❯" : ""}</span><span class="n">${i + 1}.</span><span class="label">${esc(o.label)}${o.hint ? `  <span class="hint">${esc(o.hint)}</span>` : ""}</span></div>`;
          });
          h += `<div class="foot">↑↓ to move · enter to select · esc to cancel</div>`;
        }
        node.innerHTML = h;
        if (spec.text) {
          const line = node.querySelector("input.line");
          menu.input = line;
          line.focus();
          line.setSelectionRange(line.value.length, line.value.length);
        }
      };
      const pick = (i) => { const o = spec.options[i]; if (o && !o.off) done(o.value, o.label); };
      menu = {
        node, input: null,
        cancel: () => done(null),
        key(e) {
          if (e.key === "Escape") { e.preventDefault(); done(null); return true; }
          if (spec.text) {
            if (e.key === "Enter") {
              e.preventDefault();
              const v = node.querySelector("input.line").value.trim();
              if (v) done(v, spec.mask ? "•".repeat(8) : v);
            }
            return true;
          }
          const step = (d) => { const n = spec.options.length; for (let k = 0; k < n; k++) { sel = (sel + d + n) % n; if (!spec.options[sel].off) break; } paint(); };
          if (e.key === "ArrowDown" || e.key === "Tab") { e.preventDefault(); step(1); }
          else if (e.key === "ArrowUp") { e.preventDefault(); step(-1); }
          else if (e.key === "Enter") { e.preventDefault(); pick(sel); }
          else if (/^[1-9]$/.test(e.key)) { e.preventDefault(); pick(Number(e.key) - 1); }
          return true;
        },
      };
      node.addEventListener("click", (e) => { const o = e.target.closest(".opt[data-i]"); if (o) pick(Number(o.dataset.i)); });
      add(node);
      if (!spec.text) input.blur();
      paint();
      scroll();
    });
  }
  const askText = (q, opt = {}) => ask({ q, text: true, ...opt });

  // ---------- views ----------
  function welcome() {
    const m = me();
    const where = S.clan ? `clan <b>${esc(S.clan.name)}</b>` : "no clan yet";
    add(el(
      `<span class="star">✻</span> <b>Welcome to meshmog</b>\n\n` +
      `  <span class="dim">Pool GPUs with friends. Run models none of you could run alone.</span>\n\n` +
      `  <span class="dim">${esc(m.member.handle)} · ${esc(m.accel)} · lends ${gb(m.member.hw.budget_bytes, 0)} · ${where}</span>`,
      "welcome"));
  }

  function hwLine(m) {
    const hw = m.member.hw || {};
    if (!num(hw.budget_bytes)) return `<span class="faint">no GPU memory to lend</span>`;
    return `${gb(hw.budget_bytes, 0)}`;
  }
  function memberStatus(m) {
    if (m.self) return `<span class="green">you</span>`;
    if (!m.verified) return `<span class="faint">heard of</span>`;
    if (!m.online) return `<span class="faint">offline</span>`;
    if (!m.member.sharing) return `<span class="yellow">online, not lending</span>`;
    if (!m.member.hw?.engine) return `<span class="yellow">online, no engine</span>`;
    if (m.member.busy_with) return `<span class="blue">lending to ${esc(handleOf(m.member.busy_with))}</span>`;
    return `<span class="green">online</span>`;
  }
  function rosterHTML() {
    if (!S.clan) return `Not in a clan. ${cmdLink("/create")} one or ${cmdLink("/join")} with an invite code.`;
    const rows = S.members.map((m) => [
      `<span class="fg">${esc(m.member.handle)}</span>`,
      esc(m.accel || "?"),
      hwLine(m),
      m.self ? "" : m.online ? `${num(m.rtt_ms).toFixed(num(m.rtt_ms) < 10 ? 1 : 0)} ms` : "",
      memberStatus(m),
    ]);
    let h = table([{ t: "member" }, { t: "hardware", cls: "opt" }, { t: "lends", cls: "r" }, { t: "link", cls: "r" }, { t: "status" }], rows);
    const free = S.clan.seats - S.members.length;
    h += `\n<span class="fg">${gb(S.pooled, 0)}</span> pooled across ${plural(1 + onlineMates().length, "machine")} · ${free > 0 ? plural(free, "open seat") : "clan is full"}${S.pro ? "" : ` <span class="faint">(free clans hold ${S.clan.seats})</span>`}`;
    if (S.clan.engine_mismatch) h += `\n<span class="yellow">Engine versions differ across the clan. Mismatched machines are left out of raids: run the same meshmog engine build everywhere.</span>`;
    if (mates().length === 0) h += `\n<span class="dim">Just you so far. ${cmdLink("/invite")} a friend.</span>`;
    return h;
  }
  const showClan = () => liveTool("clan", "Clan", S.clan ? S.clan.name : "none", () => ({ html: rosterHTML() }));

  function loadoutHTML() {
    const m = me(), hw = m.member.hw;
    const accs = (hw.accelerators || []).map((a) => `${esc(a.name)} <span class="faint">${esc(a.api)} · ${gb(a.mem_total, 0)}</span>`).join("\n           ") || `<span class="faint">none found (CPU only)</span>`;
    const rows = [
      ["handle", `<span class="fg">${esc(m.member.handle)}</span>`],
      ["gpu", accs],
      ["cpu", `${esc(hw.cpu)} <span class="faint">${hw.cores} threads · ${gb(hw.ram_bytes, 0)} RAM</span>`],
      ["lends", `<span class="fg">${gb(hw.budget_bytes, 0)}</span> <span class="faint">${hw.manual ? "set by you" : "detected"}</span>`],
      ["sharing", S.settings.sharing ? `<span class="green">on</span> <span class="faint">clanmates can borrow this GPU</span>` : `<span class="yellow">off</span>`],
      ["engine", S.engine ? `llama.cpp ${esc(S.engine)}` : `<span class="red">not installed</span> <span class="faint">run: meshmog engine install</span>`],
      ["disk", `${gb(hw.disk_free, 0)} free <span class="faint">${esc(S.model_dir)}</span>`],
      ["peer id", `<span class="faint">${esc(S.peer_id)}</span>`],
    ];
    return rows.map(([k, v]) => `${k.padEnd(9)}  ${v}`).join("\n") + `\n\n<span class="dim">Change with ${cmdLink("/settings")}.</span>`;
  }
  const showLoadout = () => liveTool("loadout", "Loadout", me().member.handle, () => ({ html: loadoutHTML() }));

  async function showInvite() {
    if (!S.clan) { say(`Create a clan first: ${cmdLink("/create")}`); return; }
    try {
      const r = await api("/api/clan/invite");
      const tail = r.addrs.some((a) => a.startsWith("100."));
      tool("Invite", S.clan.name,
        `Send this to a friend. They run meshmog and paste it into <span class="fg">/join</span>.\n` +
        `<span class="code">${esc(r.invite)}</span>${copyBtn(r.invite, "copy invite")}  ${copyBtn("meshmog clan join " + r.invite, "copy as command")}\n\n` +
        `<span class="dim">It works for anyone who can reach this machine at ${esc(r.addrs.join(" or "))}.\n` +
        (tail ? `Friends in other houses: share your tailnet with them (Tailscale is free) and the first address works from anywhere.`
              : `That is your home network only. For friends in other houses, put both machines on a Tailscale tailnet (free) and make a new invite.`) +
        `\nTreat the code like a password: it is the key to the clan.</span>`);
    } catch (e) { sayErr(e.message); }
  }

  async function createClan(name) {
    name = name || (await askText("Name your clan", { placeholder: "night shift" }));
    if (!name) return;
    let handle;
    if (!onboarded && me().member.handle === defaultHandle) handle = await askText("Your handle in the clan", { value: me().member.handle });
    try {
      S = await api("/api/clan/create", { name, handle: handle || "" });
      onState();
      say(`Clan <b>${esc(S.clan.name)}</b> founded. You are its first machine.`, "ok");
      await showInvite();
    } catch (e) { sayErr(e.message); }
  }
  async function joinClan(code) {
    code = code || (await askText("Paste the invite code", { placeholder: "mmclan1.…" }));
    if (!code) return;
    setBusy("Joining the clan");
    try {
      S = await api("/api/clan/join", { invite: code });
      onState();
      say(`Joined <b>${esc(S.clan.name)}</b>.`, "ok");
      showClan();
      say(`Next: ${cmdLink("/models")} shows what the clan can run together.`);
    } catch (e) { sayErr(e.message); }
    setBusy("");
  }
  async function leaveClan() {
    if (!S.clan) return say("Not in a clan.");
    const v = await ask({ q: `Leave ${S.clan.name}?`, sub: "This machine stops lending its GPU and forgets the clan. You need a new invite to come back.", options: [{ label: "Stay", value: 0 }, { label: "Leave the clan", value: 1 }] });
    if (!v) return;
    try { S = await api("/api/clan/leave", {}); onState(); say("Left the clan.", "ok"); } catch (e) { sayErr(e.message); }
  }

  async function settings() {
    for (;;) {
      const s = S.settings, hw = me().member.hw;
      const v = await ask({
        q: "Settings",
        options: [
          { label: `Lend my GPU to the clan: ${s.sharing ? "on" : "off"}`, value: "sharing" },
          { label: `Memory I lend: ${gb(hw.budget_bytes, 0)}${hw.manual ? "" : " (auto)"}`, value: "budget" },
          { label: `Download models clanmates ask for: ${s.auto_download ? "on" : "off"}`, value: "auto" },
          { label: `Context length: ${s.ctx_size} tokens`, value: "ctx" },
          { label: `Handle: ${s.handle}`, value: "handle" },
          { label: "Done", value: null },
        ],
      });
      if (!v) return;
      try {
        if (v === "sharing") S = await api("/api/settings", { sharing: !s.sharing });
        if (v === "auto") S = await api("/api/settings", { auto_download: !s.auto_download });
        if (v === "budget") {
          const t = await askText("GB of memory to lend (0 = detect automatically)", { value: String(s.budget_gb || 0) });
          if (t !== null && !isNaN(Number(t))) S = await api("/api/settings", { budget_gb: Number(t) });
        }
        if (v === "ctx") {
          const t = await ask({ q: "Context length", sub: "Longer context needs more memory on the raid leader.", options: [8192, 16384, 32768, 65536, 131072].map((n) => ({ label: `${n} tokens`, value: n })) });
          if (t) S = await api("/api/settings", { ctx_size: t });
        }
        if (v === "handle") {
          const t = await askText("Handle", { value: s.handle });
          if (t) S = await api("/api/settings", { handle: t });
        }
        onState();
      } catch (e) { sayErr(e.message); }
    }
  }

  // ---------- models / tier list ----------
  let lastFits = null;
  function holders(fp, file) {
    return S.members.filter((m) => (m.self || (m.online && m.verified)) && (m.member.models || []).some((x) => x.state === "ready" && ((fp && x.fingerprint === fp) || (file && x.file === file))));
  }
  function fitRow(f, i) {
    const m = f.model, q = f.quant;
    const tier = f.mode === "nofit" ? `<span class="tier x">·</span>` : `<span class="tier ${f.tier}">${f.tier}</span>`;
    const tags = [m.moe ? `${m.active_b ? m.active_b + "B active" : "MoE"}` : "dense"].join(" ");
    let how;
    if (f.mode === "solo") how = `<span class="green">solo</span>`;
    else if (f.mode === "clan") how = `<span class="accent">clan</span> <span class="faint">${f.shares.map((s) => esc(s.handle)).join(" + ")}</span>`;
    else how = `<span class="faint">needs ${gb(f.short, 0)} more</span>`;
    const dl = (S.downloads || []).find((d) => d.file === q.file && (d.state === "downloading" || d.state === "verifying"));
    let disk = "";
    if (dl) disk = `<span class="blue">${pct(num(dl.done), num(dl.bytes))}%</span>`;
    else if (f.mode !== "nofit") disk = f.missing.length === 0 ? `<span class="green">on disk</span>` : f.have.includes(S.peer_id) ? `<span class="yellow">${f.missing.length} need it</span>` : `<span class="faint">download</span>`;
    return [
      `<span class="faint">${String(i + 1).padStart(2)}</span>`, tier,
      `<span class="${f.mode === "nofit" ? "dim" : "fg"}">${esc(m.name)}</span> <span class="faint">${esc(q.name)}</span>`,
      gb(q.bytes, 0), `<span class="faint">${tags}</span>`,
      f.mode === "nofit" ? "" : `~${f.est_tps >= 10 ? Math.round(f.est_tps) : f.est_tps} tok/s`, how, disk,
    ];
  }
  const rank = (f) => ({ clan: 0, solo: 1, nofit: 2 }[f.mode]);
  async function showModels(filter) {
    let tl;
    try { tl = await api("/api/tierlist"); } catch (e) { return sayErr(e.message); }
    // Best quant per model first, so the list is not three rows of the same thing.
    const seen = new Set(), top = [], rest = [];
    for (const f of tl.fits) {
      if (filter && !(f.model.tags || []).includes(filter) && !f.model.name.toLowerCase().includes(filter)) continue;
      if (f.mode !== "nofit" && !seen.has(f.model.id)) { seen.add(f.model.id); top.push(f); } else rest.push(f);
    }
    const out = rest.filter((f) => f.mode === "nofit" && !seen.has(f.model.id)).filter((f) => (seen.has("x" + f.model.id) ? false : seen.add("x" + f.model.id)));
    const fits = top.concat(out.slice(0, 5));
    fits.sort((a, b) => rank(a) - rank(b));
    lastFits = { fits, local: tl.local.filter((l) => !l.in_catalog) };
    const head = [{ t: "#" }, { t: "" }, { t: "model" }, { t: "size", cls: "r" }, { t: "", cls: "opt" }, { t: "est. speed", cls: "r opt" }, { t: "runs" }, { t: "" }];
    const section = (title, mode) => {
      const rows = lastFits.fits.map((f, i) => [f, i]).filter(([f]) => f.mode === mode).map(([f, i]) => fitRow(f, i));
      return rows.length ? `<span class="faint">${title}</span>\n` + table(head, rows) + "\n" : "";
    };
    liveTool("models", "TierList", `${gb(S.pooled, 0)} pooled, ${plural(1 + onlineMates().length, "machine")}`, () => {
      let h = section("runs once the clan pools memory", "clan") + section("fits on this machine alone", "solo") + section("out of reach for now", "nofit");
      h = h.replace(/\n$/, "");
      if (lastFits.local.length) {
        h += `\n<span class="faint">also on this machine</span>\n`;
        h += table([{ t: "#" }, { t: "model" }, { t: "size", cls: "r" }, { t: "who has it" }], lastFits.local.map((l, i) => [
          `<span class="faint">${String(lastFits.fits.length + i + 1).padStart(2)}</span>`,
          `<span class="fg">${esc(l.name)}</span> <span class="faint">${esc(l.file)}</span>`, gb(l.bytes, 0),
          holders(l.fingerprint).map((m) => esc(m.member.handle)).join(", "),
        ]));
      }
      h += `\n<span class="dim">S ≥30 tok/s · A ≥15 · B ≥7 · C ≥2. Speeds are estimates from hardware and link latency.\nPick one: ${cmdLink("/raid 1", "/raid <#>")}. Clan splits put layers on each machine by the memory it lends.</span>`;
      return { html: h };
    });
  }

  async function raid(arg) {
    if (!S.engine) return sayErr("The llama.cpp engine is not installed on this machine. Run `meshmog engine install` in a terminal, then restart meshmog.");
    if (!lastFits) await showModels();
    if (!lastFits) return;
    const all = lastFits.fits.map((f) => ({ fit: f })).concat(lastFits.local.map((l) => ({ local: l })));
    let pick;
    if (arg && /^\d+$/.test(arg)) pick = all[Number(arg) - 1];
    else if (arg) pick = all.find((x) => (x.fit ? x.fit.model.name + " " + x.fit.catalog_id : x.local.name + " " + x.local.file).toLowerCase().includes(arg.toLowerCase()));
    if (!pick) {
      const runnable = all.filter((x) => x.local || x.fit.mode !== "nofit").slice(0, 9);
      const i = await ask({ q: "Raid with which model?", options: runnable.map((x, k) => ({ value: k + 1, label: x.fit ? `${x.fit.model.name} ${x.fit.quant.name}` : x.local.name, hint: x.fit ? `${gb(x.fit.quant.bytes, 0)} · ${x.fit.mode} · tier ${x.fit.tier}` : `${gb(x.local.bytes, 0)} · local file` })) });
      if (!i) return;
      pick = runnable[i - 1];
    }
    if (pick.local) return startRaid({ fingerprint: pick.local.fingerprint }, pick.local.name);
    const f = pick.fit;
    if (f.mode === "nofit") return say(`<b>${esc(f.model.name)} ${esc(f.quant.name)}</b> needs ${gb(f.short, 0)} more pooled memory. ${cmdLink("/invite")} another machine, or pick a smaller quant.`);
    if (f.have.includes(S.peer_id)) return startRaid({ catalog_id: f.catalog_id }, f.model.name);
    const others = f.shares.filter((s) => s.peer_id !== S.peer_id).map((s) => s.handle);
    const v = await ask({
      q: `Download ${f.model.name} ${f.quant.name} (${gb(f.quant.bytes, 0)})?`,
      sub: `From huggingface.co/${esc(f.model.repo)} · license ${esc(f.model.license)}` + (others.length ? `\nEach machine in the split downloads its own copy: ${esc(others.join(", "))} will be asked too.` : ""),
      options: [{ label: "Download, then start the raid", value: 1 }, { label: "Cancel", value: 0 }],
    });
    if (!v) return;
    try {
      const r = await api("/api/models/download", { catalog_id: f.catalog_id });
      pendingRaid = { catalog_id: f.catalog_id, file: f.quant.file, name: f.model.name };
      const notes = Object.entries(r.clanmates || {}).map(([pid, st]) => `${esc(handleOf(pid))}: ${esc(st)}`);
      showDownloads();
      if (notes.length) say(`Asked clanmates to fetch it. ${notes.join(" · ")}`);
    } catch (e) { sayErr(e.message); }
  }
  function showDownloads() {
    liveTool("downloads", "Download", "huggingface.co", () => {
      const ds = S.downloads || [];
      if (!ds.length) return { html: "nothing downloading" };
      const rows = ds.map((d) => {
        const p = num(d.bytes) ? num(d.done) / num(d.bytes) : 0;
        const st = d.state === "downloading" ? `${bar(p, 20)} ${pct(num(d.done), num(d.bytes))}% <span class="faint">${gb(d.done)} of ${gb(d.bytes)} · ${(num(d.bps) / 1e6).toFixed(0)} MB/s</span>`
          : d.state === "ready" ? `<span class="green">done</span>` : d.state === "error" ? `<span class="red">${esc(d.error)}</span>` : esc(d.state);
        return `<span class="fg">${esc(d.file)}</span>\n${st}`;
      });
      // Clanmates fetching the same files.
      for (const m of mates()) for (const x of m.member.models || []) if (x.state === "downloading") rows.push(`<span class="fg">${esc(m.member.handle)}</span> <span class="faint">${esc(x.file)}</span>\n${bar(num(x.progress), 20)} ${Math.round(num(x.progress) * 100)}%`);
      const busy = ds.some((d) => d.state === "downloading" || d.state === "verifying");
      return { html: rows.join("\n"), dot: busy ? "busy" : "ok" };
    });
  }

  async function startRaid(req, name) {
    try {
      S = await api("/api/raid/start", req);
      onState();
      showRaid(name);
    } catch (e) { sayErr(e.message); }
  }
  function raidHTML() {
    const a = activeRaid();
    if (!a) return { html: `No raid running. ${cmdLink("/models")} to pick a model.` };
    const r = a.raid;
    const stateCls = { ready: "green", generating: "green", error: "red", waiting: "yellow" }[r.state] || "blue";
    let h = `<span class="fg">${esc(r.model_name)}</span> <span class="${stateCls}">${esc(r.state)}</span>${r.detail ? ` <span class="dim">${esc(r.detail)}</span>` : ""}`;
    if (!a.mine) h += `\nled by <span class="fg">${esc(a.leader)}</span> <span class="dim">you reach it through the clan link</span>`;
    if (a.mine && S.raid_plan?.length) {
      const total = S.raid_plan.reduce((t, p) => t + num(p.bytes), 0) || 1;
      h += "\n" + table([{ t: "machine" }, { t: "layers" }, { t: "weights", cls: "r" }, { t: "" }, { t: "traffic", cls: "r opt" }], S.raid_plan.map((p) => [
        `<span class="fg">${esc(p.handle)}</span>`, esc(p.layers), gb(p.bytes), bar(num(p.bytes) / total),
        p.peer_id === S.peer_id ? `<span class="faint">leader</span>` : `<span class="faint">↑${gb(p.tx_bytes, 2)} ↓${gb(p.rx_bytes, 2)}</span>`,
      ]));
    } else if (!a.mine) h += `\nmachines: ${r.members.map((p) => esc(handleOf(p))).join(" + ")}`;
    if (num(r.tokens_per_sec) > 0) h += `\n<span class="fg">${num(r.tokens_per_sec).toFixed(1)} tok/s</span> decode · ${num(r.prompt_per_sec).toFixed(0)} tok/s prefill · ${num(r.tokens_total).toLocaleString()} tokens so far`;
    if (S.tune?.length) h += `\nauto-tune: ` + S.tune.map((t) => `${t.placement} ${t.error ? "failed" : t.tps.toFixed(1) + " tok/s"}${t.picked ? " ✓" : ""}`).join(" · ");
    if (r.state === "ready" || r.state === "generating") h += `\n<span class="dim">Type a message to chat. Tools use ${cmdLink("/api")}. ${a.mine ? cmdLink("/stop") + " ends the raid." : ""}</span>`;
    const dot = r.state === "error" ? "err" : r.state === "ready" || r.state === "generating" ? "ok" : "busy";
    return { html: h, dot };
  }
  const showRaid = (name) => liveTool("raid", "Raid", name || activeRaid()?.raid.model_name || "status", raidHTML);

  async function stopRaid() {
    if (!S.raid) return say(S.remote_raid ? `That raid is led by ${esc(S.remote_raid.handle)}; only they can stop it.` : "No raid running.");
    try { S = await api("/api/raid/stop", {}); onState(); say("Raid stopped. Clanmates have their memory back.", "ok"); } catch (e) { sayErr(e.message); }
  }

  function showAPI() {
    const base = S.api;
    tool("API", "OpenAI-compatible",
      `Every clan member gets the raid's model at <span class="fg">${esc(base)}</span> on their own machine.\n` +
      `Use any model name and any API key: requests go to whichever clanmate is leading the raid.\n\n` +
      `<span class="faint"># curl</span>\n<span class="code">curl ${esc(base)}/chat/completions -H 'Content-Type: application/json' -d '{"model":"meshmog","messages":[{"role":"user","content":"hello"}]}'</span>` +
      `<span class="faint"># OpenAI SDKs, aider, Continue, Open WebUI, Cline, anything with a base URL setting</span>\n<span class="code">OPENAI_BASE_URL=${esc(base)}\nOPENAI_API_KEY=meshmog</span>` +
      `${copyBtn(base, "copy base URL")}`);
  }

  function showLedger() {
    if (!S.pro) return proPitch("The fair-share ledger");
    const tok = {}, lent = {};
    for (const m of S.members) {
      for (const u of m.member.usage || []) tok[u.peer_id] = (tok[u.peer_id] || 0) + num(u.prompt_tokens) + num(u.completion_tokens);
      for (const l of m.member.lent || []) lent[m.member.peer_id] = (lent[m.member.peer_id] || 0) + num(l.seconds);
    }
    const rows = S.members.map((m) => [`<span class="fg">${esc(m.member.handle)}</span>`, (tok[m.member.peer_id] || 0).toLocaleString(), fmtDur(lent[m.member.peer_id] || 0)]);
    tool("Ledger", "since each machine last restarted", table([{ t: "member" }, { t: "tokens used", cls: "r" }, { t: "GPU time lent", cls: "r" }], rows));
  }
  const fmtDur = (s) => (s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 60 ? `${Math.round(s / 60)} min` : `${s} s`);

  async function tune() {
    if (!S.pro) return proPitch("Auto-tune");
    if (!S.raid) return say(`Start a raid first: ${cmdLink("/models")}`);
    say("Auto-tune reloads the model once per placement and times each one. This takes a few minutes.");
    setBusy("Auto-tuning the raid");
    try {
      const r = await api("/api/raid/autotune", {});
      tool("AutoTune", "placements", r.results.map((t) => `${t.placement.padEnd(8)} ${t.error ? `<span class="red">${esc(t.error)}</span>` : `<span class="fg">${t.tps.toFixed(1)} tok/s</span>`}${t.picked ? ` <span class="green">kept</span>` : ""}`).join("\n"));
    } catch (e) { sayErr(e.message); }
    setBusy("");
  }

  const PRO_URL = "https://meshmog.pdl.wtf/#pricing";
  function proPitch(feature) {
    tool("Pro", "$30/month per clan",
      `${feature ? `<span class="fg">${esc(feature)}</span> is part of meshmog Pro.\n\n` : ""}` +
      `One license covers the whole clan. Split four ways it is $7.50 each.\n\n` +
      `  <span class="fg">16 machines</span> per clan instead of 4\n` +
      `  <span class="fg">Parallel slots</span>: up to 4 clanmates generating at the same time\n` +
      `  <span class="fg">Fair-share ledger</span>: tokens each member used against GPU time each lent\n` +
      `  <span class="fg">Auto-tune</span>: measures every placement on your real links and keeps the fastest\n\n` +
      `Everything else is free and MIT licensed, and stays that way.\n` +
      (S.clan ? `Your clan ID, for checkout: <span class="fg">${esc(S.clan.id)}</span>\n` : "") +
      `Get a license at <a href="${PRO_URL}" target="_blank" rel="noopener">${PRO_URL.replace("https://", "")}</a>, then ${cmdLink("/license")} to install it.`);
  }
  function showPro() {
    if (!S.pro) return proPitch();
    const d = new Date(S.pro.expires * 1000).toISOString().slice(0, 10);
    tool("Pro", "active", `Licensed to <span class="fg">${esc(S.pro.email)}</span> · ${S.pro.seats} machines · renews or expires ${d}\nCovers every machine in <span class="fg">${esc(S.clan.name)}</span>.\n${cmdLink("/ledger")} · ${cmdLink("/tune")} · parallel slots: ${cmdLink("/slots 4")}`);
  }
  async function installLicense(tok) {
    tok = tok || (await askText("Paste your Pro license", { placeholder: "MMPRO1.…" }));
    if (!tok) return;
    try { S = await api("/api/license", { token: tok }); onState(); say("Pro is active for the whole clan. It reaches clanmates within a few seconds.", "ok"); } catch (e) { sayErr(e.message); }
  }
  async function slots(n) {
    if (!S.pro) return proPitch("Parallel slots");
    if (!S.raid) return say("Start a raid first.");
    n = Math.max(1, Math.min(4, Number(n) || 4));
    await startRaid({ fingerprint: S.raid.model_fingerprint, slots: n, placement: S.raid.placement }, S.raid.model_name);
  }

  // ---------- chat ----------
  function md(text) {
    const parts = text.split(/```/);
    let h = "";
    parts.forEach((p, i) => {
      if (i % 2) {
        const nl = p.indexOf("\n");
        const code = nl >= 0 && /^[\w+-]*$/.test(p.slice(0, nl)) ? p.slice(nl + 1) : p;
        h += `<pre><code>${esc(code.replace(/\n$/, ""))}</code></pre>`;
      } else {
        h += esc(p)
          .replace(/`([^`\n]+)`/g, "<code>$1</code>")
          .replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
          .replace(/^#{1,6} (.*)$/gm, '<span class="h">$1</span>');
      }
    });
    return h;
  }
  async function chat(text) {
    if (!raidUsable()) {
      const a = activeRaid();
      if (a) say(`The raid is ${esc(a.raid.state)}${a.raid.detail ? `: ${esc(a.raid.detail)}` : ""}. Give it a moment.`);
      else if (!S.clan) say(`No model is running yet. Start with ${cmdLink("/create")} or ${cmdLink("/join")}, or see what this machine runs alone with ${cmdLink("/models")}.`);
      else say(`No model is running yet. ${cmdLink("/models")} shows what the clan can run, ${cmdLink("/raid")} starts one.`);
      return;
    }
    history.push({ role: "user", content: text });
    const node = add(el(rowHTML("⏺", `<span class="md"></span>`, "busy")));
    const target = node.querySelector(".md"), dot = node.querySelector(".dot");
    abort = new AbortController();
    setBusy("Thinking");
    let acc = "", timings = null, leader = "";
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST", signal: abort.signal, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "meshmog", stream: true, messages: history, timings_per_token: false }),
      });
      leader = r.headers.get("X-Meshmog-Raid-Leader") || "";
      if (!r.ok) throw new Error((await r.json().catch(() => null))?.error?.message || `${r.status}`);
      const rd = r.body.getReader(), dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
          let j;
          try { j = JSON.parse(line.slice(6)); } catch { continue; }
          if (j.timings) timings = j.timings;
          if (j.error) throw new Error(j.error.message || "engine error");
          const d = j.choices?.[0]?.delta?.content;
          if (d) {
            if (!acc) setBusy("Generating");
            acc += d;
            const stick = atBottom();
            target.innerHTML = md(acc);
            if (stick) scroll();
          }
        }
      }
      dot.className = "dot";
    } catch (e) {
      dot.className = "dot err";
      if (e.name === "AbortError") target.innerHTML = md(acc) + `<span class="dim">${acc ? "\n" : ""}Interrupted by user</span>`;
      else target.innerHTML = md(acc) + `<span class="red">${acc ? "\n" : ""}${esc(e.message)}</span>`;
    }
    if (acc) history.push({ role: "assistant", content: acc });
    else history.pop();
    if (timings) {
      const via = leader ? ` · via ${esc(leader)}` : "";
      node.insertAdjacentHTML("beforeend", outHTML(`${num(timings.predicted_per_second).toFixed(1)} tok/s · ${timings.predicted_n} tokens${via}`));
    }
    abort = null;
    setBusy("");
    paintStatus();
  }

  // ---------- commands ----------
  const COMMANDS = [
    ["/models", "Tier list: what your clan can run, ranked", (a) => showModels(a)],
    ["/raid", "Start a raid: one model split across the clan", (a) => raid(a)],
    ["/status", "The running raid: who holds what, how fast", () => showRaid()],
    ["/stop", "End the raid and free everyone's memory", stopRaid],
    ["/clan", "Roster: members, hardware, links", showClan],
    ["/invite", "Get an invite code for a friend", showInvite],
    ["/create", "Found a clan", (a) => createClan(a)],
    ["/join", "Join a clan with an invite code", (a) => joinClan(a)],
    ["/loadout", "This machine's hardware and what it lends", showLoadout],
    ["/settings", "Sharing, memory cap, context length, handle", settings],
    ["/api", "Point your coding tools at the clan's model", showAPI],
    ["/downloads", "Model download progress", showDownloads],
    ["/pro", "Pro: bigger clans, parallel slots, ledger, auto-tune", showPro],
    ["/license", "Install a Pro license for the clan", (a) => installLicense(a)],
    ["/ledger", "Pro: who used what, who lent what", showLedger],
    ["/tune", "Pro: measure placements and keep the fastest", tune],
    ["/slots", "Pro: let several clanmates generate at once", (a) => slots(a)],
    ["/leave", "Leave the clan", leaveClan],
    ["/new", "Start a fresh conversation", () => { history = []; say("New conversation. The model has forgotten the last one.", "ok"); }],
    ["/clear", "Clear the screen", () => { log.innerHTML = ""; live = {}; welcome(); }],
    ["/help", "Show commands", help],
  ];
  const ALIAS = { "/tierlist": "/models", "/tier": "/models", "/roster": "/clan", "/hardware": "/loadout", "/profile": "/loadout", "/start": "/raid", "/quit": "/stop", "/?": "/help", "/config": "/settings", "/upgrade": "/pro" };
  function help() {
    tool("Help", "commands", COMMANDS.map(([n, d]) => `<a href="#" data-cmd="${n}" class="fg">${n.padEnd(11)}</a> ${esc(d)}`).join("\n") +
      `\n\n<span class="dim">Anything else you type goes to the model once a raid is running. Esc interrupts a reply.</span>`);
  }
  async function run(text) {
    text = text.trim();
    if (!text) return;
    if (menu) menu.cancel();
    echo(text);
    scroll();
    if (text === "?") return help();
    if (!text.startsWith("/")) return chat(text);
    const sp = text.indexOf(" ");
    let name = (sp < 0 ? text : text.slice(0, sp)).toLowerCase();
    const arg = sp < 0 ? "" : text.slice(sp + 1).trim();
    name = ALIAS[name] || name;
    const c = COMMANDS.find((x) => x[0] === name);
    if (!c) return say(`Unknown command ${esc(name)}. ${cmdLink("/help")} lists them.`);
    try { await c[2](arg); } catch (e) { sayErr(e.message); }
  }

  // ---------- slash completion ----------
  let slashSel = 0, slashList = [];
  function paintSlash() {
    const v = input.value;
    slashList = v.startsWith("/") && !v.includes(" ") && !menu ? COMMANDS.filter((c) => c[0].startsWith(v.toLowerCase())) : [];
    if (slashSel >= slashList.length) slashSel = 0;
    slash.innerHTML = slashList.slice(0, 9).map((c, i) => `<div class="c ${i === slashSel ? "sel" : ""}" data-c="${c[0]}"><span class="name">${c[0]}</span><span>${esc(c[1])}</span></div>`).join("");
    $("under").style.display = slashList.length ? "none" : "";
  }
  slash.addEventListener("click", (e) => { const c = e.target.closest("[data-c]"); if (c) { input.value = ""; paintSlash(); run(c.dataset.c); } });
  function resize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 220) + "px"; }
  input.addEventListener("input", () => { slashSel = 0; paintSlash(); resize(); });

  document.addEventListener("keydown", (e) => {
    if (menu) { if (menu.key(e)) return; }
    if (e.key === "Escape" && abort) { abort.abort(); e.preventDefault(); return; }
    if (e.target !== input) {
      if (e.key.length === 1 && !e.metaKey && !e.ctrlKey && !e.altKey) input.focus();
      return;
    }
    if (slashList.length) {
      if (e.key === "ArrowDown") { e.preventDefault(); slashSel = (slashSel + 1) % Math.min(9, slashList.length); return paintSlash(); }
      if (e.key === "ArrowUp") { e.preventDefault(); slashSel = (slashSel - 1 + Math.min(9, slashList.length)) % Math.min(9, slashList.length); return paintSlash(); }
      if (e.key === "Tab") { e.preventDefault(); input.value = slashList[slashSel][0] + " "; return paintSlash(); }
      if (e.key === "Enter" && !e.shiftKey && slashList[slashSel][0] !== input.value.trim().toLowerCase()) { e.preventDefault(); input.value = ""; const c = slashList[slashSel][0]; paintSlash(); return run(c); }
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      const v = input.value;
      if (!v.trim() || abort) return;
      typed.push(v); typedAt = typed.length;
      input.value = ""; paintSlash(); resize();
      run(v);
    } else if (e.key === "ArrowUp" && !input.value.includes("\n") && typed.length) {
      e.preventDefault(); typedAt = Math.max(0, typedAt - 1); input.value = typed[typedAt]; resize();
    } else if (e.key === "ArrowDown" && !input.value.includes("\n") && typedAt < typed.length) {
      e.preventDefault(); typedAt++; input.value = typed[typedAt] || ""; resize();
    } else if (e.key === "Escape") { input.value = ""; paintSlash(); resize(); }
  });

  // ---------- state stream ----------
  function notices() {
    if (!prev) return;
    const was = new Map(prev.members.map((m) => [m.member.peer_id, m]));
    for (const m of S.members.slice(1)) {
      const o = was.get(m.member.peer_id);
      if (m.verified && m.online && (!o || !o.verified)) say(`<b>${esc(m.member.handle)}</b> joined the clan with ${esc(m.accel)}, lending ${gb(m.member.hw.budget_bytes, 0)}. Pool is now ${gb(S.pooled, 0)}.`, "ok");
      else if (o && o.verified && o.online && !m.online) say(`<b>${esc(m.member.handle)}</b> went offline.`, "accent");
      else if (o && o.verified && !o.online && m.online) say(`<b>${esc(m.member.handle)}</b> is back online.`, "ok");
    }
    const r0 = prev.raid?.state, r1 = S.raid?.state;
    if (r1 === "ready" && r0 && r0 !== "ready" && r0 !== "generating") say(`Raid ready: <b>${esc(S.raid.model_name)}</b> ${esc(S.raid.detail)}. Type a message, or point your tools at ${cmdLink("/api")}.`, "ok");
    if (r1 === "error" && r0 !== "error") sayErr(`Raid failed: ${S.raid.detail}`);
    if (!prev.remote_raid && S.remote_raid && !S.raid) say(`<b>${esc(S.remote_raid.handle)}</b> started a raid with <b>${esc(S.remote_raid.raid.model_name)}</b>. You can use it from here: type a message, or see ${cmdLink("/api")}.`, "ok");
    if (!prev.pro && S.pro) say("This clan now has Pro.", "ok");
  }
  function onState() {
    notices();
    paintStatus();
    for (const k in live) live[k].paint();
    if (pendingRaid) {
      const have = (me().member.models || []).some((x) => x.state === "ready" && x.file === pendingRaid.file);
      const failed = (S.downloads || []).some((d) => d.file === pendingRaid.file && (d.state === "error" || d.state === "cancelled"));
      if (have) { const p = pendingRaid; pendingRaid = null; startRaid({ catalog_id: p.catalog_id }, p.name); }
      else if (failed) pendingRaid = null;
    }
    prev = S;
  }

  let defaultHandle = "";
  async function onboard() {
    onboarded = false;
    defaultHandle = me().member.handle;
    if (S.clan) {
      showClan();
      if (activeRaid()) showRaid();
      else say(`${cmdLink("/models")} shows what the clan can run. ${cmdLink("/help")} lists everything.`);
      onboarded = true;
      return;
    }
    showLoadout();
    const v = await ask({
      q: "How do you want to start?",
      options: [
        { label: "Create a clan", hint: "then invite friends to pool GPUs", value: "create" },
        { label: "Join a clan", hint: "I have an invite code", value: "join" },
        { label: "Look around solo", hint: "see what this machine runs alone", value: "solo" },
      ],
    });
    if (v === "create") await createClan();
    else if (v === "join") await joinClan();
    else if (v === "solo") await showModels();
    onboarded = true;
  }

  async function boot() {
    try { S = await api("/api/state"); } catch (e) { add(el(`<span class="red">Cannot reach the meshmog daemon: ${esc(e.message)}</span>`)); return; }
    welcome();
    paintStatus();
    prev = S;
    const es = new EventSource("/api/events");
    es.onmessage = (ev) => { S = JSON.parse(ev.data); onState(); };
    let down = false;
    es.onerror = () => { if (!down) { down = true; $("status").innerHTML = `<span class="red">daemon unreachable · retrying</span>`; } };
    es.onopen = () => { down = false; };
    onboard();
  }
  boot();
})();
