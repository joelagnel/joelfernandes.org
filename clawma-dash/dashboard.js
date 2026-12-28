"use strict";

// Read the same files and use the same color thresholds as bench/plot_history.py.
const url = new URL(location.href);
function selectDataset(id) {
    const select = document.getElementById(id);
    select.value = url.searchParams.get(id);
    if (!select.value) select.selectedIndex = 0;
    select.onchange = () => {
        url.searchParams.set(id, select.value);
        location.assign(url);
    };
    return select.selectedOptions[0];
}
const device = selectDataset("device");
const rtx = device.value === "rtx6000";
const selectedModel = selectDataset("model");
const model = selectedModel.value;
const name = selectedModel.text;
const qwen = model === "qwen4";
const dataDir = "./" + selectedModel.dataset.dir + "/";
const museReference = rtx && model === "muse";
function datasetFiles(model, rtx) {
    if (model === "qwen4" && !rtx) return ["timeline-post05.csv", "effects-0.5.csv", "effects-post05.csv"];
    const suffix = model + (rtx ? "-rtx6000" : "") + ".csv";
    return ["timeline-" + suffix, "effects-" + suffix];
}
const files = datasetFiles(model, rtx);
document.title = "Clawma · " + name + " · " + device.text;
const profiles = {
    inkling: ["UD-Q4_K_XL with a Q8_0 DSpark draft", "--spec-type draft-dspark --spec-draft-n-max 2 --n-gpu-layers-draft 99 --spec-draft-sampling probabilistic --temp 1 --top-p 1 --top-k 0 --min-p 0"],
    nemotron: ["NVIDIA 24GB GGUF with a LiLiCorr draft", "--spec-type draft-lilicorr --spec-draft-n-max 7 --n-gpu-layers-draft 99 --temp 1 --top-p 0.95 --top-k 40 --min-p 0.05"],
    muse: ["UD-Q4_K_XL with a Q4_K_M DFlash draft", "--spec-type draft-dflash2 --spec-draft-n-max 7 --temp 1 --top-p 0.95 --top-k 64 --min-p 0.05 --reasoning-effort high --skip-chat-parsing"],
};
const teal = "var(--teal)", blue = "var(--blue)", purple = "var(--purple)";
const metrics = {
    // Display name, detail, line color, filters, unit and precision.
    pp:       ["Cold prefill NP1", "8k · C1", teal, "prefill", "tok/s", 0],
    pp_np4:   ["Cold prefill NP4", "8k · C4 aggregate", teal, "prefill", "tok/s", 0],
    out:      ["AgentPerf", "Output", blue, "decode"],
    agent:    ["AgentPerf", "End to end", blue, ""],
    n4:       ["AgentPerf ×4", "Aggregate", blue, ""],
    c1:       ["SpeedBench C=1", "Per user", teal, "decode"],
    c4:       ["SpeedBench C=4", "Aggregate", teal, "decode"],
    pp512:    ["llama-bench", "512 prefill", teal, "prefill", "tok/s", 0],
    pp1024:   ["llama-bench", "1k prefill", teal, "prefill", "tok/s", 0],
    pp4:      ["llama-bench", "4k prefill", teal, "prefill", "tok/s", 0],
    pp8:      ["llama-bench", "8k prefill", teal, "prefill", "tok/s", 0],
    attft:    ["AgentPerf TTFT", "Median", purple, "latency", "ms", 0],
    c1ttft:   ["SpeedBench TTFT", "C=1 median", purple, "latency", "ms", 0],
    save:     ["Checkpoint save", "Per turn", purple, "latency", "ms", 2],
    restore:  ["Checkpoint restore", "Per turn", purple, "latency", "ms", 2],
    ppl512:   ["Perplexity", "µbatch 512", blue, "accuracy", "PPL", 3],
    kld512:   [museReference ? "KL vs #34" : "KL vs BF16", "µbatch 512", blue, "accuracy", "nats", 4],
    top512:   [museReference ? "Top-1 vs #34" : "Top-1 vs BF16", "µbatch 512", blue, "accuracy", "%", 2],
};
const $ = selector => document.querySelector(selector);
const chart = $("#chart"), viewport = $("#viewport"), overview = $("#overview");
// Mirror the shortlist in PATCHES.md without fetching the full notes on startup.
const priorities = new Set(["20", "31", "10"]);
const hint = $("#inspect").textContent;
const percent = value => (value > 0 ? "+" : "") + value.toFixed(value && Math.abs(value) < .005 ? 3 : 2) + "%";
let allBuilds, selectedBuilds, builds, keys;

function add(parent, tag, text, cls) {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    if (cls) item.className = cls;
    parent.append(item);
    return item;
}

// Effects include quoted descriptions. Split commas and newlines outside quotes.
function csv(text, file, required) {
    const rows = [];
    let row = [], field = "", quoted = false;
    for (const ch of text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n") + "\n") {
        if (ch === '"') quoted = !quoted;
        if (!quoted && (ch === "," || ch === "\n")) {
            row.push(field.startsWith('"') ? field.slice(1, -1).replaceAll('""', '"') : field.trim());
            field = "";
            if (ch === "\n") {
                if (row.length > 1 || row[0]) rows.push(row);
                row = [];
            }
        } else field += ch;
    }
    const header = rows.shift();
    required ??= file === files[0] ? ["change", "kind"] : ["patch", "unit", "change_pct"];
    if (quoted || !header || required.some(k => !header.includes(k)) ||
        rows.some(r => r.length !== header.length)) {
        throw new Error("Check the CSV format in " + file);
    }
    return rows.map(r => Object.fromEntries(header.map((k, i) => [k, r[i]])));
}

function number(raw) {
    if (!raw) return NaN;
    const clean = raw.replace(/[*†]+$/, "");
    if (!clean || !Number.isFinite(+clean)) throw new Error("Invalid measurement “" + raw + "”");
    return +clean;
}

function patchId(row) {
    const id = row.change.split(/[ |]/)[0];
    return /^\d+$/.test(id) && row.kind !== "reference" ? id : "";
}

function build(row, effects, previous, fields = keys) {
    const patch = patchId(row);
    const tests = patch ? effects.filter(t => t.patch === patch) : [];
    const retests = patch ? effects.filter(t => t.patch === patch + " retest") : [];
    const groups = patch ? effects.filter(t => /^\d+[–-]\d+$/.test(t.patch) &&
        t.patch.split(/[–-]/)[1] === patch) : [];
    // Derive each trend once, before filtering, for both the cell and the column.
    const title = row.change.replaceAll("|", " · ");
    const trends = {};
    for (const k of fields) {
        if (!row[k] || row.kind === "reference") continue;
        const prior = previous[k];
        if (patch && !row[k + "_delta"] && prior?.value > 0) {
            const [name, detail, , , unit = "tok/s"] = metrics[k];
            trends[k] = {
                metric: name + " · " + detail, unit, before: prior.raw, after: row[k],
                change_pct: String((number(row[k]) / prior.value - 1) * 100),
                design: "Previous sample · " + prior.title,
            };
        }
        previous[k] = { title, raw: row[k], value: number(row[k]) };
    }
    return { row, patch, tests, retests, groups, trends, title };
}

function scoreBuild(build, confirmedOnly) {
    const tests = confirmedOnly ? build.tests.filter(t => t.evidence === "confirmed") : build.tests;
    const speedTrends = confirmedOnly ? [] : Object.values(build.trends).filter(t => ["ms", "tok/s"].includes(t.unit));
    const gains = tests.filter(t => ["ms", "tok/s"].includes(t.unit) && t.change_pct)
        .concat(speedTrends)
        .map(t => number(t.change_pct) * (t.unit === "ms" ? -1 : 1)).sort((a, b) => a - b);
    const count = gains.length, mid = Math.floor(count / 2);
    const gain = count % 2 ? gains[mid] : (gains[mid - 1] + gains[mid]) / 2;
    return { ...build, confirmedOnly, trendCount: speedTrends.length, gain, count };
}

function heat(gain) {
    if (!Number.isFinite(gain)) return "var(--blank)";
    if (Math.abs(gain) < .5) return "var(--neutral)";
    const level = [1, 2, 5, 10].filter(n => Math.abs(gain) >= n).length;
    return `var(--${gain > 0 ? "gain" : "loss"}-${level})`;
}

function describe(b) {
    if (!b.count) return b.confirmedOnly ? "No confirmed speed change" : "No speed comparison";
    const note = b.trendCount ? ` · ${b.trendCount} ${b.trendCount === 1 ? "trend" : "trends"} included` : "";
    return `${percent(b.gain)} median gain · ${b.count} ${b.count === 1 ? "metric" : "metrics"}${note}`;
}

// Read PATCHES.md only after a patch is opened. Keep one copy per page load.
let notesRequest;
function readNotes() {
    if (!notesRequest) {
        if (location.protocol === "file:") throw new Error("Choose PATCHES.md");
        notesRequest = fetch("./PATCHES.txt", { cache: "no-store" }).then(response => {
            if (!response.ok) throw new Error("Missing PATCHES.md");
            return response.text();
        }).then(indexNotes).catch(error => {
            notesRequest = null;
            throw error;
        });
    }
    return notesRequest;
}

function indexNotes(text) {
    const sections = new Map();
    for (const block of text.replace(/\r/g, "").split(/^## /m).slice(1)) {
        const [title, ...lines] = block.trimEnd().split("\n");
        const number = title.match(/^(\d+)\. /)?.[1];
        sections.set(number || title, { title, lines });
    }
    function table(heading) {
        return (sections.get(heading)?.lines || []).filter(line => line.startsWith("| "))
            .map(line => line.slice(1, -1).split(" | ").map(cell => cell.trim()));
    }
    const index = new Map();
    const ranked = table("Upstream priorities").filter(([id]) => /^\d+$/.test(id));
    const shortlist = new Map(ranked.map(([id, , reason, evidence], i) =>
        [id, { rank: (i + 1) + " of " + ranked.length, reason: evidence ? reason : "", evidence: evidence || reason }]));
    const primary = table("Benchmark changes by patch");
    const inventory = table("Inventory");
    const release = sections.get("Changes in clawma-0.4")?.lines || [];
    const split = release.findIndex(line => line.startsWith("**21–29."));
    for (const [id, label, source, author, flags, speed, accuracy] of table("Summary")) {
        const title = label.split(" · [**★ Upstream priority**]")[0];
        if (!/^\d+$/.test(id)) continue;
        const test = primary.find(row => row[0].startsWith(id + " · "));
        const section = sections.get(id);
        const shared = !section && +id >= 21 && +id <= 29;
        const lines = section?.lines || (shared ? release.slice(split) : id === "20" ? release.slice(0, split) : []);
        const field = key => lines.find(line => line.startsWith("- " + key + ": "))?.split(": ").slice(1).join(": ");
        const related = inventory.filter(row => row[2]?.endsWith("implementation in patch " + id));
        const kernel = lines.find(line => {
            const range = line.match(/^- \*\*(\d+)(?:–(\d+))?\.\*\*/);
            return range && +id >= +range[1] && +id <= +(range[2] || range[1]);
        });
        const intro = lines.find(line => /^(?:\*\*20\. |[A-Z]|- Fix 1: )/.test(line));
        index.set(id, { title: section?.title.replace(/^\d+\. /, "") || title, source, author, flags,
            speed, accuracy, test, shared, lines, related, summary: title, priority: shortlist.get(id),
            what: field("What it does") || kernel?.replace(/^- \*\*[^*]+\*\* /, "") || intro?.replace(/^- /, ""),
            otherModels: field("Other models"),
            caution: field("Caveat"), enable: field("Enable"), performance: field("Performance"),
            validation: field("Accuracy"), combined: field("Combined changes") });
    }
    return index;
}

// Render only text, code, emphasis and documented links. Never inject Markdown as HTML.
function noteText(parent, text) {
    const pattern = /\x60([^\x60]+)\x60|\*\*([^*]+)\*\*|!?\[([^\]]+)\]\(([^)]+)\)|(https:\/\/github\.com\/[\w./-]+(?:\/\d+)?)|#(\d{4,})\b/g;
    let pos = 0;
    for (const m of text.matchAll(pattern)) {
        parent.append(text.slice(pos, m.index));
        pos = m.index + m[0].length;
        if (m[1]) add(parent, "code", m[1]);
        else if (m[2]) add(parent, "strong", m[2]);
        else {
            const url = m[4] || m[5] || "https://github.com/ggml-org/llama.cpp/pull/" + m[6];
            let href;
            if (url.startsWith("https://")) href = url;
            else if (url.startsWith("#")) href = "./PATCHES.html" + url;
            else if (/^[\w/-][\w./-]*\.(?:md|csv|html|png)(?:#[\w-]+)?$/i.test(url) && !url.includes("..")) {
                href = "./" + url;
            }
            const pr = url.match(/\/pull\/(\d+)/);
            const label = m[3]?.replaceAll("\x60", "") || (pr ? "PR #" + pr[1] : url);
            if (!href) parent.append(label);
            else {
                const a = add(parent, "a", label);
                a.href = href;
                a.target = "_blank";
                a.rel = "noopener noreferrer";
            }
        }
    }
    parent.append(text.slice(pos));
}

function fullNotes(parent, patch) {
    if (!patch.lines.length) return;
    const pane = add(parent, "details");
    add(pane, "summary", patch.shared ? "Shared prefill notes and results · 21–29" : "Full implementation and test notes");
    renderNotes(pane, patch.lines);
}

function renderNotes(pane, lines) {
    let table;
    for (const line of lines) {
        if (/^\s*<!--.*-->\s*$/.test(line)) continue;
        if (line.startsWith("|")) {
            if (/^\|[-: |]+\|$/.test(line)) continue;
            const tag = table ? "td" : "th";
            if (!table) table = add(add(pane, "div", "", "table-scroll"), "table");
            const tr = add(table, "tr");
            for (const value of line.slice(1, -1).split("|")) noteText(add(tr, tag), value.trim());
        } else {
            table = null;
            if (!line.trim()) continue;
            const isHeading = line.startsWith("### ");
            noteText(add(pane, isHeading ? "h3" : "p"), line.trim().replace(/^(?:- |### )/, ""));
        }
    }
}

function priorityNote(parent, priority) {
    const heading = add(parent, "strong", "★ Upstream priority " + priority.rank);
    add(heading, "br");
    heading.append("Qwen4 on DGX Spark ");
    if (priority.reason) {
        const why = add(parent, "p", "", "priority-reason");
        add(why, "b", "Why prioritize this patch? ");
        noteText(why, priority.reason);
    }
    noteText(add(parent, "p"), priority.evidence);
}

async function showNotes(build) {
    const panel = add($("#patch-about"), "section");
    const id = build.patch;
    panel.textContent = "Reading patch notes…";
    try {
        const patch = (await readNotes()).get(id);
        if (!panel.isConnected) return;
        if (!patch) {
            panel.textContent = "No entry for this patch in PATCHES.md yet.";
            return;
        }
        panel.replaceChildren();
        const title = $("#test-title");
        title.replaceChildren();
        noteText(title, id + " · " + patch.title);
        const byline = add(panel, "div", "", "byline");
        noteText(byline, patch.author + " · " + (patch.source === "none (Clawma)" ? "Clawma" : patch.source.replace(/^\[#/, "PR [#")));
        for (const entry of patch.related) noteText(byline, " · Related PR " + entry[1] + " (separate implementation)");
        if (patch.priority) {
            const note = add(panel, "div", "", "priority-note");
            priorityNote(note, patch.priority);
        }
        if (!qwen) {
            if (patch.what && !/[%→]|tok\/s/.test(patch.what)) noteText(add(panel, "p"), patch.what);
            if (patch.otherModels) {
                add(panel, "p", "In this run · " + name + " on " + device.text, "reason");
                noteText(add(panel, "p"), patch.otherModels);
            } else {
                add(panel, "p", "The measurements below are for " + name + " on " + device.text + ". A cumulative build can include code paths this model never uses.");
            }
            const link = add(panel, "a", "Original Qwen4 notes and evidence");
            link.href = "./PATCHES.html";
            link.target = "_blank";
            return;
        }
        if (patch.test) noteText(add(panel, "p", "", "reason"), patch.test[6]);
        if (patch.what) noteText(add(panel, "p"), patch.what);
        const facts = add(panel, "dl");
        function fact(key, value) {
            if (!value) return;
            add(facts, "dt", key);
            noteText(add(facts, "dd"), value);
        }
        fact("Setting", patch.enable || patch.flags);
        fact("Measured", patch.performance && patch.performance.length < 340 ? patch.performance : patch.speed);
        fact("Evidence", patch.test?.[5]);
        fact("Accuracy", patch.validation && patch.validation.length < 250 ? patch.validation : patch.accuracy);
        fact("Combined", patch.combined);
        if (patch.caution) noteText(add(panel, "p", "", "caution"), patch.caution);
        if (patch.summary !== patch.title && /\x60/.test(patch.summary)) fact("Change", patch.summary);
        fullNotes(panel, patch);
    } catch {
        panel.textContent = "Patch notes unavailable. Open PATCHES.md to load the descriptions.";
        const input = add(panel, "input");
        input.type = "file";
        input.accept = ".txt,.md";
        input.setAttribute("aria-label", "Select PATCHES.md");
        input.onchange = () => {
            if (input.files[0]) {
                notesRequest = input.files[0].text().then(indexNotes);
                panel.remove();
                showNotes(build);
            }
        };
    }
}

function showTests(b) {
    $("#test-title").textContent = b.title;
    const page = new URL(location.href);
    page.searchParams.set("patch", b.patch);
    $("#patch-link").href = page.href;
    $("#patch-about").replaceChildren();
    showNotes(b);
    const details = $("#details");
    details.replaceChildren();
    add(details, "h3", name + " · " + device.text);
    add(details, "p", describe(b) + ". Lower times are better. Percentages keep their original sign.");
    add(details, "p", "All measurements appear below. Treat speed changes as exploratory unless marked confirmed.");
    for (const [name, list] of [
        ["Individual tests", b.tests],
        ["≈ Trends from previous samples", Object.values(b.trends)],
        ["Shared comparisons · excluded from the median", b.groups],
        ["MXFP8 correction with patch 33 enabled · excluded from the median", b.retests],
    ]) {
        if (!list.length) continue;
        add(details, "h3", name);
        const sharedDesign = list.every(t => t.design === list[0].design) && list[0].design;
        if (sharedDesign) add(details, "small", sharedDesign);
        for (const test of list) {
            const article = add(details, "article");
            if (test.change_pct) add(article, "span", percent(number(test.change_pct)));
            add(article, "b", (list === b.groups ? test.patch + " · " : "") + test.metric);
            if (test.before && test.after) {
                const display = x => number(x).toLocaleString("en-US", { maximumFractionDigits: 4 });
                add(article, "small", `${display(test.before)} → ${display(test.after)} ${test.unit}`);
            }
            if (test.evidence) add(article, "b", test.evidence);
            if (test.design && !sharedDesign) add(article, "small", test.design);
        }
    }
    $("#tests").showModal();
    $("#tests").scrollTop = 0;
}

function addColumn(parent, b, index) {
    const priority = priorities.has(b.patch);
    const title = b.title + (priority ? " · Upstream priority" : "");
    const col = add(parent, "div", "", priority ? "column priority" : "column");
    col.setAttribute("role", "columnheader");
    Object.assign(col.dataset, { index, gain: b.gain, count: b.count, kind: b.row.kind });
    col.style.setProperty("--tint", heat(b.gain));
    const label = add(col, b.patch ? "button" : "div");
    const [id, ...lines] = b.row.change.split("|");
    if (qwen && rtx && b.row.kind === "reference") lines.push("Dell");
    add(label, "strong", id);
    label.append("\n" + lines.join("\n"));
    if (b.patch) {
        label.setAttribute("aria-label", title + " · View tests");
        label.onclick = () => showTests(b);
    }
    add(col, "small", b.count ? `${b.trendCount ? "≈ " : ""}${percent(b.gain)} · ${b.count}` : b.row.kind === "reference" ? "Reference" : "—");
    col.title = title + " · " + describe(b);
    col.onmouseenter = label.onfocus = () => $("#inspect").textContent = col.title;

    const jump = add(overview, "button", b.patch || (b.row.kind === "reference" ? "◆" : "·"));
    if (priority) jump.classList.add("priority");
    jump.title = col.title;
    jump.setAttribute("aria-label", "Jump to " + title);
    jump.style.setProperty("--tint", heat(b.gain));
    jump.onclick = () => {
        const step = col.getBoundingClientRect().width;
        const shown = Math.round((availableWidth()) / step);
        viewport.scrollLeft = (index - Math.floor(shown / 2)) * step;
        $("#inspect").textContent = col.title;
    };
}

function draw(parent, tag, attrs) {
    const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) item.setAttribute(k, v);
    parent.append(item);
    return item;
}

// Match the plotted endpoint to its own run. The previous dot can be
// from a different session, even when it represents the same build.
const effectLabels = {
    pp: ["Cold 8k", "Cold 8k NP1"], pp_np4: ["Cold 8k NP4 aggregate"],
    out: ["AgentPerf output"], agent: ["AgentPerf end to end"], n4: ["AgentPerf ×4", "AgentPerf x4"],
    attft: ["AgentPerf median TTFT", "AgentPerf TTFT"],
    c1: ["SpeedBench C1"], c4: ["SpeedBench C4"], c1ttft: ["SpeedBench TTFT"],
    pp512: ["llama-bench pp512"], pp1024: ["llama-bench pp1024"],
    pp4: ["llama-bench pp4096", "llama-bench 4k"], pp8: ["llama-bench pp8192", "llama-bench 8k"],
    save: ["Checkpoint save per turn"], restore: ["Checkpoint restore per turn"],
    ppl512: ["Perplexity at ubatch 512"], kld512: ["Mean KL vs BF16 at ubatch 512", "Mean KL vs #34 at ubatch 512"],
    top512: ["Top-1 agreement at ubatch 512"],
};

function comparisonAt(build, key, value) {
    if (!value) return;
    const clean = value.replace(/[*†]+$/, "");
    const digits = clean.split(".")[1]?.length || 0;
    const matches = t => effectLabels[key]?.includes(t.metric) && t.after && number(t.after).toFixed(digits) === clean;
    return build.tests.find(matches) || build.groups.find(matches);
}

function baseline(test) {
    if (!test?.before) return "control";
    const pair = test.design?.match(/, (upstream|\d+) → (\d+)\./);
    const label = pair && pair[2] === test.patch ? (pair[1] === "upstream" ? "upstream" : "#" + pair[1]) : "control";
    const value = number(test.before).toLocaleString("en-US", { maximumFractionDigits: 4 });
    const rounded = test.design === "Published rounded rates" ? ", rounded" : "";
    return label + " (" + value + " " + test.unit + rounded + ")";
}

// Benchmarks identify the workload. The independent metric filter picks the
// kind of measurement (for example, latency) within that workload.
const suites = {
    agent: ["AgentPerf", "out agent attft save restore n4"],
    speed: ["SpeedBench", "c1 c1ttft c4"],
    cold: ["Cold prefill", "pp pp_np4"],
    bench: ["llama-bench", "pp512 pp1024 pp4 pp8"],
    quality: ["WikiText-2", "ppl512 kld512 top512"],
};
const axisLabels = {
    pp: "8k · C1", pp_np4: "8k · C4", attft: "Median TTFT", c1ttft: "Median TTFT",
    save: "Checkpoint save", restore: "Checkpoint restore",
};
const suiteFor = Object.fromEntries(Object.entries(suites).flatMap(([id, [, fields]]) =>
    fields.split(" ").map(field => [field, id])));

function axisLabel(key) {
    return axisLabels[key] || (suiteFor[key] === "quality" ? metrics[key][0] : metrics[key][1]);
}

function methodFor(key) {
    const context = qwen ? 65536 : 131072;
    const single = "-np 1 -c " + context;
    const multi = "-np 4 -c " + context;
    const aiperf = "aiperf profile --model m --endpoint-type chat --streaming --use-server-token-count";
    const tokenizer = (qwen && !rtx ? " --tokenizer-trust-remote-code" : "") + " --tokenizer $CLAWMA_TOKENIZER";
    const timing = key === "save" || key === "restore";
    const direction = ["ms", "nats", "PPL"].includes(metrics[key][4]) ? "Lower" : "Higher";
    const method = (meaning, procedure, args, note, slots = "") => ({
        meaning: meaning + " " + direction + " is better.", procedure, args, note, slots,
    });
    switch (suiteFor[key]) {
        case "agent": {
            const parallel = key === "n4";
            const measurement = {
                out: "Generation rate after the first token of each turn. The current replay counts 30,715 tokens divided by generation seconds.",
                agent: "End-to-end output rate. Divide all 30,883 output tokens by replay seconds, including prompt processing and waits for first tokens.",
                n4: "Total throughput of four simultaneous replays. Divide 123,532 output tokens by the elapsed wall time for all four processes.",
                attft: "The median time from request to first token across 168 turns, in milliseconds. Paired results average the run medians.",
                save: "Mean time spent saving target checkpoints per replay turn, in milliseconds. Includes host registration when used.",
                restore: "Mean time spent restoring target checkpoints per replay turn, in milliseconds. This is part of the wait for the next token.",
            };
            const setup = parallel ? "Run four independent processes with separate output directories and cache namespaces. Set i to 0, 1, 2 or 3, one per process." :
                "Use one server slot and replay the recorded requests in order.";
            return method(measurement[key],
                "AA AgentPerf 0.4.0 replays eight agent tasks over 168 turns. Exact output lengths use ignore_eos. Tool execution and tool grammars are disabled. " + setup,
                "agentperf-local run --replay agentperf-default-v1 --model m --base-url http://127.0.0.1:$PORT/v1 --output-dir DIR --output-token-policy exact --tool-choice none --tool-mode none --cache-namespace " +
                    (parallel ? "clawma-rtx21-client-$i --timeout-seconds 600" : "clawma-rtx-18 --timeout-seconds 300") + " --no-progress",
                timing ? "Time checkpoint calls during single-slot AgentPerf. The matched series runs the same timer on every build. Older comparisons used separate instrumented runs. Sum the partial target state call times and divide by 168. The timer excludes the draft state and full prompt-cache transfers. Patch 31 enables LLAMA_SERVER_CHECKPOINT_REUSE=1. Patch 33 tests GGML_CUDA_PAGEABLE_BATCH=1 with reuse enabled." :
                    parallel ? "This optional test starts a fresh four-slot server. The historical sweep through patch 29 keeps earlier four-client scores." :
                    "Run one replay after SpeedBench C1 on the same server. Open a patch heading to see the two builds and the number of pairs.",
                parallel ? "-np 4 -c 262144" : single);
        }
        case "speed": {
            const c = key === "c1ttft" ? 1 : Number(key.slice(1));
            const requests = c === 1 ? 10 : 16;
            const warm = c === 1 ? 3 : 4;
            return method(key === "c1ttft" ? "Median time to first token in milliseconds for a single active client." :
                c === 1 ? "Mean output rate seen by a single user, in tokens per second." :
                    "Aggregate output tokens per second across " + c + " active clients.",
                "AIPerf 0.12 streams NVIDIA SPEED-Bench qualitative coding prompts using server token counts. At concurrency " + c + ", run " + warm + " warmups and measure " + requests + " requests.",
                aiperf + " --url http://127.0.0.1:$PORT --custom-dataset-type speed_bench_coding --input-file $CLAWMA_SPEED_DATA --concurrency " + c + " --osl 4096 --request-count " + requests + " --warmup-request-count " + warm + tokenizer + " --random-seed 42",
                c === 1 ? "Run this first on a fresh one-slot server, followed by AgentPerf and cold prefill." :
                    "This optional test uses four slots in the matched series. Earlier releases used 16 slots. The historical sweep through patch 29 keeps earlier four-client scores.",
                c === 1 ? single : multi);
        }
        case "cold": {
            const parallel = key === "pp_np4";
            const concurrency = parallel ? 4 : 1;
            const warmups = parallel ? 4 : 2;
            return method(parallel ?
                "Aggregate input tokens per second across four simultaneous requests. AIPerf divides all measured input tokens by benchmark wall time, including the short outputs." :
                "Single-client prompt throughput. Divide mean input tokens by median time to first token in seconds.",
                "AIPerf targets fresh 8,192-token prompts with 16 output tokens. Discard " + warmups +
                " warmups and measure 12 requests at concurrency " + concurrency + ".",
                aiperf + " --url http://127.0.0.1:$PORT --isl 8192 --isl-stddev 0 --osl 16 --osl-stddev 0 --concurrency " +
                concurrency + " --request-count 12 --warmup-request-count " + warmups +
                tokenizer + " --random-seed 7",
                (parallel ? "A fresh four-slot server runs only cold prefill. " :
                    "The one-slot run follows SpeedBench and AgentPerf on the same server. ") +
                "Compare patches within the row. The two workloads use different timing windows.",
                parallel ? multi : single);
        }
        case "bench": {
            const n = benchTokens[key];
            return method("Prompt processing tokens per second for " + n.toLocaleString("en-US") + " input tokens, with no generated tokens.",
                "Run all four sizes together on an idle " + device.text + " without HTTP. Each run uses three repetitions per size. Open a patch to see the measured rounds. Reverse the order of builds each round.",
                "llama-bench -m $CLAWMA_MODEL -p 512,1024,4096,8192 -n 0 -b 4096 -ub 4096" + (qwen ? " -at bf16" : "") + " -fa 1 -r 3 -o jsonl",
                qwen ? "Omit -at bf16 before patch 5. For steady-state comparisons, first run the whole command once to warm the embedding rows. Patch 30 uses a fresh timing of 29. Open a patch heading for pair counts and earlier test settings." : "Use F32 activations across the series. Open a patch for the number of completed pairs.");
        }
        case "quality":
            if (museReference) {
                return method({
                    ppl512: "Perplexity of the Glimmer UD-Q4_K_XL target on WikiText-2.",
                    kld512: "Mean KL divergence from the saved distribution of build 34 with the same weights.",
                    top512: "Percentage of positions that select the same most likely token as the saved build 34 reference.",
                }[key], "Save build 34 logits on twelve 2,048-token chunks. Compare both target builds with that file. The reference stores compressed probabilities.",
                "llama-perplexity -m $MODEL -f wiki.test.raw --kl-divergence-base $REF -c 2048 --chunks 12 -b 2048 -ub 512 -ngl 99 -fa on\n" +
                "llama-perplexity -m $MODEL --kl-divergence-base $REF --kl-divergence -c 2048 --chunks 12 -b 2048 -ub 512 -ngl 99 -fa on",
                "This checks for drift from the control. Qwen4 uses its own BF16 reference.");
            }
            return method({
                ppl512: "Perplexity measures how well the model predicts the recorded next tokens.",
                kld512: "Mean KL divergence in nats from the BF16 reference measures the difference in predicted distributions.",
                top512: "Percentage of positions where the model and BF16 reference choose the same most likely token.",
            }[key], "Compare the NVFP4-HQ target against BF16 on twelve WikiText-2 chunks of 2,048 tokens. The chart isolates a 512-token microbatch limit.",
            "llama-perplexity -m $CLAWMA_MODEL --kl-divergence-base $REF --kl-divergence -c 2048 --chunks 12 -b 2048 -ub 512 -ngl 99 -fa on --act-type bf16",
            rtx ? "The Dell Qwen4 baseline uses a BF16 reference." : "Patches 30–34 use the corrected MXFP8 cache and a shared BF16 reference. Open a cell for the current run count. Open patch 15 for the comparison between the original cache and its correction with patch 33 enabled. Relative percentage changes appear in the cells. These results do not enter the speed score.");
    }
}

const servingLabels = {
    pp: "Cold NP1", c1: "SpeedBench C1", c1ttft: "SpeedBench TTFT",
    out: "AgentPerf output", agent: "AgentPerf end to end", attft: "AgentPerf TTFT",
};

function engineRow(tbody, key, label, samples, perCellCount) {
    const tr = add(tbody, "tr");
    tr.dataset.metric = key;
    const unit = metrics[key][4] || "tok/s";
    const head = add(tr, "th", label);
    head.scope = "row";
    add(head, "small", unit);
    for (const sample of samples) {
        if (!sample) {
            add(tr, "td", "—");
            continue;
        }
        const { value, rows } = sample;
        const td = add(tr, "td");
        add(td, "strong", value.toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2}));
        const times = rows.map(r => r.seconds).filter(Number.isFinite);
        const duration = times.length === rows.length ? elapsed(summarize(times).median) : "—";
        add(td, "small", (perCellCount ? "n=" + rows.length + " · " : "") + duration);
    }
    const [clawma, flare] = samples;
    if (!clawma || !flare) {
        add(tr, "td", "—");
        return;
    }
    const gap = 100 * (clawma.value / flare.value - 1);
    const change = add(tr, "td", percent(gap));
    if (Math.abs(gap) >= .5) change.dataset.faster = String(unit === "ms" ? gap < 0 : gap > 0);
}

// The Dell has different cohorts for individual metrics. Reuse the chart's
// matched rounds, including the separate ten-run Qwen4 confirmation series.
async function showDellComparison(parent) {
    const ctx = activeContext();
    // HyperFlare ran on the Dell. Keep that comparison on the original machine
    // even when the heatmap uses a newer paired sweep on another host.
    let control = allBuilds.find(b => b.patch === "34");
    if (ctx.qwen && control?.tests.length) {
        const [row] = await readRuns("rtx6000-dell-control.csv", ["change", "kind"], ctx.dir);
        control = build(row, [], {});
    }
    const engines = [control, allBuilds.find(b => b.row.kind === "reference")];
    const box = add(parent, "section", "", "engine-comparison");
    add(box, "strong", name + " · RTX PRO 6000");
    add(box, "p", "Each score shows the run count and median command time, including warmups. " +
        "Fewer than five runs are preliminary. Metrics from one command share its time.");
    if (ctx.qwen) add(box, "p", "Clawma C1 throughput and cold NP4 use separate sets of ten runs each. " +
        "C1 first-token times come from the full suite, so the run counts and durations can differ.");
    if (ctx.model === "muse") add(box, "p", "HyperFlare failed the Muse replay, so its AgentPerf results are unavailable.");
    if (ctx.model === "nemotron") add(box, "p", "No compatible single-GPU HyperFlare core was available for Bolt.");
    const tbody = sampleTable(box, ["Benchmark", "Clawma 34", "HyperFlare", "Gap"]);
    for (const [key, label] of Object.entries({ ...servingLabels, pp_np4: "Cold NP4" })) {
        const samples = await Promise.all(engines.map(async b => {
            if (!b?.row[key]) return;
            const test = b.row[key + "_delta"] && comparisonAt(b, key, b.row[key]);
            const series = await cellRuns(b, key, test, ctx);
            const value = number(b.row[key]);
            if (!series || !checkRuns(series, value, test)) throw new Error(key);
            await attachTimes(series, key, ctx, b.patch || "hf");
            return {value, rows: series.rows};
        }));
        engineRow(tbody, key, label, samples, true);
    }
    add(box, "p", "Gap compares Clawma with HyperFlare 0.7.9. Lower TTFT is better. " +
        "Weights and speculation differ. A dash means no comparable measurement.");
    add(box, "a", "Run times (CSV)").href = dataDir + timingFile(ctx);
    add(box, "h3", "Dell measurements and test settings");
}

// Count complete server sessions, not requests or individual replay turns.
async function showSparkComparison(parent) {
    const file = "spark-single-sessions.csv";
    const fields = [...Object.keys(servingLabels), "ttft_s", "generation_s", "wall_s"];
    const sessions = await readRuns(file, ["engine", "run", "client_limit", "kv_limit", ...fields]);
    const ctx = activeContext();
    const engines = [
        { id: "clawma-34", label: "Clawma 34", patch: "34", file: sampleFile("34", "agent", ctx) },
        { id: "hyperflare-0.7.9", label: "HyperFlare", patch: "hf", file },
    ];
    for (const e of engines) {
        const data = sessions.filter(r => r.engine === e.id);
        if (!data.length || new Set(data.map(r => r.run)).size !== data.length ||
            data.some(r => !r.run || +r.client_limit !== 1 || +r.kv_limit !== 65536 ||
                fields.some(k => !Number.isFinite(+r[k]) || +r[k] <= 0))) throw new Error(file);
        e.rows = data.map(r => ({ round: r.run }));
        e.mean = key => summarize(data.map(r => +r[key])).mean;
    }

    const box = add(parent, "section", "", "engine-comparison");
    const preliminary = engines.some(e => e.rows.length < 5);
    add(box, "p", (preliminary ? "Preliminary · " : "") + "Mean scores across completed sessions. " +
        "Times below the scores are median command durations. Metrics from one command share that time.");
    const tbody = sampleTable(box, ["Benchmark", ...engines.map(e => e.label), "Gap"]);
    const headers = tbody.closest("table").querySelectorAll("thead th");
    engines.forEach((e, i) => add(headers[i + 1], "small", e.rows.length + (e.rows.length === 1 ? " run" : " runs")));
    const [clawma, flare] = engines;
    for (const [key, label] of Object.entries(servingLabels)) {
        const samples = await Promise.all(engines.map(async e => {
            const series = { file: e.file, rows: e.rows.map(r => ({...r})) };
            await attachTimes(series, key, ctx, e.patch);
            return { value: e.mean(key), rows: series.rows };
        }));
        engineRow(tbody, key, label, samples, false);
    }
    function seconds(key) {
        const diff = clawma.mean(key) - flare.mean(key);
        return (diff > 0 ? "+" : "") + diff.toFixed(2) + " s";
    }
    add(box, "p", "Clawma minus HyperFlare 0.7.9. Lower TTFT is better. Engine settings and dates differ.");
    add(box, "strong", "AgentPerf · time difference over 168 turns");
    const parts = add(box, "div", "", "engine-parts");
    for (const [key, title] of [["ttft_s", "First tokens"], ["generation_s", "Generation"], ["wall_s", "End to end"]]) {
        const item = add(parts, "div");
        add(item, "small", title);
        add(item, "strong", seconds(key));
    }
    add(box, "a", "Sessions (CSV)").href = dataDir + file;
    box.append(" · ");
    add(box, "a", "Run times (CSV)").href = dataDir + timingFile(ctx);
}

// The guide is large. Load it only when the comparison is expanded.
let comparisonNotes;
function addComparison(body, metric) {
    const parallelCold = !rtx && metric === "pp_np4";
    const requestCount = !rtx && metric === "c4";
    const pane = add(body, "details");
    const heading = requestCount ? "SpeedBench C4 request count on DGX Spark" :
        rtx ? "HyperFlare on the Dell RTX PRO 6000" :
        parallelCold ? "Four concurrent cold prompts on DGX Spark" : "Patch 34 and HyperFlare on DGX Spark";
    add(pane, "summary", requestCount ? "Patch 34 · 16 vs 64 requests · Five pairs" :
        rtx ? "Dell results · Current scores and run times" :
        parallelCold ? "Patch 34 vs HyperFlare · 10 pairs with four clients" :
        "Patch 34 vs HyperFlare · Single-client results");
    pane.ontoggle = async () => {
        if (!pane.open) return;
        pane.ontoggle = null;
        const content = add(pane, "div", "Loading comparison…");
        try {
            comparisonNotes ??= fetch("./RECIPES.txt", { cache: "no-store" }).then(async response => {
                if (!response.ok) throw new Error("Missing guide");
                return (await response.text()).replace(/\r/g, "").split(/^## /m);
            });
            const section = (await comparisonNotes).find(s => s.startsWith(heading + "\n"));
            if (!section) throw new Error("Missing device comparison");
            const lines = section.replaceAll("](#", "](RECIPES.html#").split("\n").slice(1);
            content.replaceChildren();
            if (!parallelCold && !requestCount) {
                const current = document.createDocumentFragment();
                try {
                    await (rtx ? showDellComparison(current) : showSparkComparison(current));
                    content.append(current);
                } catch {
                    add(content, "p", "Current session data unavailable. Reload the page to retry.");
                }
            }
            if (requestCount) content.className = "engine-comparison";
            renderNotes(content, lines);
        } catch {
            comparisonNotes = null;
            content.replaceChildren();
            const guide = add(content, "a", "Read the comparison in RECIPES.md");
            guide.href = "./RECIPES.html#" + heading.toLowerCase().replaceAll(" ", "-");
            guide.target = "_blank";
            guide.rel = "noopener";
        }
    };
}

function showMethod(key, run) {
    const [name, detail] = metrics[key];
    const m = methodFor(key);
    $("#method-title").textContent = name + " · " + detail;
    const body = $("#method-body");
    body.replaceChildren();
    add(body, "p", device.text + " · " + selectedModel.text);
    add(body, "p", m.meaning);
    const timing = add(body, "p", "", "time-summary");
    run.time.then(t => {
        timing.textContent = (t ? t.summary : noTiming) + " " + durationScale;
    });
    if (run.keys.length > 1) {
        const labels = run.keys.map(axisLabel);
        add(body, "p", "Collected together in one run · " + labels.join(" · "));
    }
    if (key === "c4") {
        if (qwen && !rtx) addComparison(body, key);
        add(body, "p", "The historical scores and timings above used 64 requests after four warmups. " +
            "Compare patch gains only within the same request count.");
    }
    add(body, "h3", key === "c4" ? "Current method · 16 requests" : "How it was run");
    add(body, "p", m.procedure);
    if (suiteFor[key] === "agent") {
        add(body, "h3", "Request sampling");
        add(body, "p", "AgentPerf’s standard preset sends temperature 0.7, top_p 0.8, top_k 20 and min_p 0. These request values override Clawma’s startup defaults.");
    }
    add(body, "h3", "Benchmark arguments");
    add(body, "pre", m.args);
    if (key === "c4") {
        add(body, "p", "To reproduce the historical scores, change only the client request count to --request-count 64. Check the original server slot count below.");
    }
    if (m.slots && !qwen) {
        const targetOnly = key === "pp_np4" && (model === "inkling" || model === "nemotron");
        const [weights, flags] = !targetOnly ? profiles[model] :
            model === "inkling" ? ["UD-Q4_K_XL target only", "--temp 1 --top-p 1 --top-k 0 --min-p 0"] :
                ["NVIDIA 24GB GGUF target only", "--temp 1 --top-p 0.95 --top-k 40 --min-p 0.05"];
        if (model === "muse") add(body, "p", "Clawma returns a single text stream for Muse. The default parser rejected 127 of 168 exact-length replay turns on upstream. The dashboard excludes that attempt.");
        if (rtx && model === "nemotron") add(body, "p", "No compatible single-GPU GB202 HyperFlare core was available for Bolt.");
        if (targetOnly && model === "nemotron") add(body, "p", "The Dell server aborted twice while rolling back speculative tokens. Only 3 of 12 requests completed on the first attempt and 1 of 12 on the retry. All Nemotron NP4 runs use the target alone. The one-slot tests keep LiLiCorr.");
        if (targetOnly && model === "inkling") add(body, "p", "The upstream server aborted twice with DSpark on the Dell. All Inkling NP4 builds use the target alone. The one-slot tests keep DSpark.");
        add(body, "h3", "Clawma server · " + weights);
        add(body, "pre", m.slots + " " + flags + " --backend-sampling -fa on --jinja -kvu --load-mode none -b 4096 -ub 4096");
    } else if (m.slots && rtx) {
        add(body, "h3", "Clawma server · Qwen4 NVFP4-HQ with a Q4_K MTP draft");
        if (allBuilds.some(b => b.tests.length)) {
            add(body, "p", "The command shows patch 34. The sweep adds --spec-draft-vocab at patch 3 and --act-type bf16 at patch 5. The HyperFlare comparison uses the original Dell runs.");
        }
        add(body, "pre", m.slots + ' --chat-template-kwargs \'{"preserve_thinking": true}\' --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic --backend-sampling --temp 1 --top-p 0.95 --top-k 20 --min-p 0 -kvu --load-mode none -b 4096 -ub 4096 --spec-draft-vocab clawma/vocab-65536.json --act-type bf16');
    } else if (m.slots) {
        add(body, "h3", "Clawma server · Recent Recipe B");
        add(body, "pre", m.slots + " --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic --backend-sampling --temp 1 --top-p 0.95 --top-k 20 --min-p 0 -kvu --load-mode none --act-type bf16 -b 4096 -ub 4096 --spec-draft-vocab clawma/vocab-65536.json");
        add(body, "p", "The cumulative Spark tests use Qwen4-35B-A3B NVFP4-HQ and a Q4_K MTP draft with a Q8_0 output head. Add --spec-draft-vocab at patch 3 and --act-type bf16 at patch 5. On 0.3–0.5, leave GGML_CUDA_DENSE_MXFP8 unset for serving or use the corrected build.");
    }
    if (rtx && model === "muse" && ["agent", "attft", "out", "pp"].includes(key)) {
        add(body, "p", "Muse HyperFlare rejected 124 of 168 AgentPerf turns because the model named an unavailable tool. Its replay cells stay blank. On this engine NP1 cold prefill follows SpeedBench C1 directly.");
    }
    const hasReference = m.slots && allBuilds.some(b => b.row.kind === "reference" && b.row[key]);
    if (hasReference && qwen && !rtx) {
        add(body, "h3", "HyperFlare 0.7.9 · DGX Spark");
        const parallelCold = key === "pp_np4";
        const singleRun = key === "n4" || key === "c4";
        const matched = !singleRun && !parallelCold;
        add(body, "p", parallelCold ?
            "The diamond shows the geometric mean of 10 sessions on December 25. Open the comparison below for both engines on the same Spark. Patch columns use the separate cumulative series." :
            singleRun ? "The reference column shows one session from December 24 with the original server settings." :
            "The reference averages completed single-client sessions. Select a measurement for its run count and elapsed time. Both engines allowed one request at a time and 65,536 KV tokens. Each ran SpeedBench C1, AgentPerf and cold prefill in order.");
        const limits = matched ? "--kv-cache-limit 65536 --max-concurrency 1" :
            parallelCold ? "--kv-cache-limit 262144 --max-concurrency 4" : "--kv-cache-limit 262144";
        add(body, "pre", "flare run CORE --deployment gb10-tp1 --served-model-name m --memory-limit 70G --embedding-table-storage ram " + limits);
        if (!singleRun) addComparison(body, key);
    }
    if (hasReference && rtx) {
        add(body, "h3", "HyperFlare 0.7.9 · RTX PRO 6000");
        add(body, "p", "The reference uses a GB202 single-GPU core with the same client workload. Its weights and speculation settings can differ from Clawma.");
        const core = {
            qwen4: "Qwen4 uses 2,048-token prefill chunks and supports speculative widths 1 through 6.",
            inkling: "Inkling uses 8,192-token prefill chunks and supports speculative widths 1 and 8.",
            muse: "Muse uses 1,024-token prefill chunks and defaults to min_p 0. Clawma’s server default is min_p 0.05. The isolated HyperFlare server uses a local socket relay that can add latency.",
        }[model];
        if (core) add(body, "p", core);
        add(body, "pre", "flare run CORE --deployment gb202-tp1 --served-model-name m --kv-cache-limit " +
            (qwen ? 65536 : 131072) + " --max-concurrency " + (key === "pp_np4" ? 4 : 1));
    }
    if (rtx && (Object.hasOwn(servingLabels, key) || key === "pp_np4")) addComparison(body, key);
    // Only the full suite continues into AgentPerf after SpeedBench C1.
    add(body, "p", m.note);
    const guide = add(body, "a", "Benchmark guide and full suite commands");
    guide.href = "./TOOLS.html#benchmark-suite";
    guide.target = "_blank";
    guide.rel = "noopener";
    $("#method").showModal();
    $("#method").scrollTop = 0;
}

function addMetric(k, coverage, run) {
    const independent = qwen && rtx && !allBuilds.some(b => b.tests.length);
    const routine = !independent && ["bench", "agent", "speed", "cold", "np4"].includes(commandFor[k]);
    const [name, detail, series, , unit = "tok/s", precision = 1] = metrics[k];
    const lower = ["ms", "PPL", "nats"].includes(unit);
    const row = add(chart, "div", "", "row");
    const suite = suiteFor[k];
    row.dataset.suite = suite;
    row.setAttribute("role", "row");
    row.style.setProperty("--series", series);
    const label = add(row, "div", "", "metric");
    const first = k === run.keys[0];
    const command = commandNames[run.kind];
    row.dataset.command = run.kind;
    row.classList.toggle("run-start", first);
    row.classList.toggle("run-end", k === run.keys.at(-1));
    const title = add(label, "button", first ? command : "");
    title.setAttribute("aria-label", command + " · " + name + " " + detail);
    label.setAttribute("role", "rowheader");
    add(title, "small", `${axisLabel(k)} · ${unit} ${lower ? "↓" : "↑"}`);
    title.onclick = () => showMethod(k, run);
    // Keep a small difference small when a filter leaves only two points.
    const values = allBuilds.map(b => number(b.row[k])).filter(Number.isFinite);
    const min = Math.min(...values), max = Math.max(...values);
    const svg = draw(row, "svg", { viewBox: `0 0 ${builds.length * 100} 80`, preserveAspectRatio: "none", "aria-hidden": true });
    let previous;
    builds.forEach((b, index) => {
        const value = b.row[k], raw = b.row[k + "_delta"] || "";
        const test = raw && comparisonAt(b, k, value);
        const evidence = test?.evidence || "exploratory";
        const delta = b.confirmedOnly && evidence !== "confirmed" ? "" : raw;
        const v = number(value);
        const trend = b.confirmedOnly ? undefined : b.trends[k];
        const d = number(trend?.change_pct ?? delta);
        const cell = add(row, "div", "", "cell");
        cell.setAttribute("role", "cell");
        Object.assign(cell.dataset, { metric: k, index, value, delta, kind: b.row.kind });
        if (raw || b.trends[k]) cell.dataset.evidence = evidence;
        cell.style.setProperty("--tint", heat(b.gain));
        // Empty routine cells are still part of the five-pair target.
        if (routine && b.patch) coverage.total++;
        if (!value && !delta) return;
        cell.style.setProperty("--heat", heat(lower ? -d : d));
        if (value) {
            const mark = value.match(/[*†]+$/)?.[0] || "";
            add(cell, "span", v.toLocaleString("en-US", { minimumFractionDigits: precision, maximumFractionDigits: precision }) + mark, "value");
            const x = index * 100 + 50;
            const y = max === min ? 40 : 53 - 26 * (v - min) / (max - min);
            if (b.row.kind === "reference") {
                draw(svg, "polygon", { points: `${x},${y-6} ${x+6},${y} ${x},${y+6} ${x-6},${y}`, fill: "var(--reference)", stroke: "var(--panel)" });
            } else {
                if (previous) {
                    const line = draw(svg, "line", { x1: previous.x, y1: previous.y, x2: x, y2: y, stroke: series, "stroke-width": 2 });
                    if (trend) {
                        line.setAttribute("stroke-dasharray", "2 4");
                        line.setAttribute("opacity", "0.55");
                    } else if (b.position !== previous.position + 1) line.setAttribute("stroke-dasharray", "5 4");
                }
                draw(svg, "circle", { cx: x, cy: y, r: 4, fill: trend ? "var(--panel)" : series, stroke: trend ? series : "var(--panel)", "stroke-width": 1.4 });
                previous = { x, y, position: b.position };
            }
        }
        const group = test && b.groups.includes(test) ? test.patch : "";
        if (delta) {
            const change = add(cell, "span", (group ? group + " · " : "") + percent(d), "delta");
            if (group) change.dataset.group = group;
        } else if (trend) {
            add(cell, "span", "≈ " + percent(d), "delta trend");
        }
        const info = [group ? "Patches " + group : b.title, name + " " + detail, value ? `${value} ${unit}` : "Separate comparison",
            trend ? `Trend ${percent(d)} · ${trend.design} (${trend.before} ${unit})` :
                delta ? percent(d) + " vs " + baseline(test) : b.patch ? "Measured value" : "Reference value",
            lower ? "Lower is better" : "Higher is better"];
        if (cell.dataset.evidence && ["ms", "tok/s"].includes(unit)) info.push(evidence);
        const pairs = test?.design?.match(/Better in (\d+)\/(\d+)/);
        if (pairs) {
            const [, wins, total] = pairs;
            if (routine && b.patch && !group && +total >= 5) coverage.ready++;
            info.push(total === "1" ? "1 pair · preliminary" : total + " pairs · better in " + wins + "/" + total + (+total < 5 ? " · preliminary" : ""));
        }
        if (qwen && !rtx && b.row.kind === "reference") {
            info.push(k === "pp_np4" ? "Geometric mean of 10 sessions" :
                k === "n4" || k === "c4" ? "1 session" : "Mean of sessions · select for run count and timing");
        }
        const caption = info.join("  ·  ");
        cell.tabIndex = 0;
        cell.setAttribute("aria-label", caption);
        cell.onmouseenter = cell.onfocus = () => $("#inspect").textContent = caption;
        cell.setAttribute("aria-haspopup", "dialog");
        cell.onclick = () => showSamples(b, k, test);
        cell.onkeydown = event => {
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                cell.click();
            }
        };
    });
    const link = add(row, "a", "Info", "method");
    link.href = "#method";
    link.dataset.key = k;
    run.time.then(t => {
        if (!link.isConnected) return;
        if (first) {
            addDurationClock(title, t?.duration, t?.summary || noTiming);
            if (t) add(link, "small", t.median, "time-hint");
        }
        link.title = t?.summary || noTiming;
        link.setAttribute("aria-description", link.title);
    });
    link.setAttribute("aria-label", "How we measured " + name + " " + detail);
    link.onclick = event => {
        event.preventDefault();
        showMethod(k, run);
    };
}

function selectPatches(input) {
    if (!input.trim()) return allBuilds;
    const selected = new Set();
    const max = Math.max(...allBuilds.map(b => +b.patch));
    for (const part of input.split(",")) {
        const match = part.trim().match(/^(\d+)(?:\s*[-–—]\s*(\d+))?$/);
        if (!match) return null;
        const first = Number(match[1]), last = Number(match[2] || match[1]);
        if (first > last) return null;
        const patches = allBuilds.filter(b => b.patch && +b.patch >= first && +b.patch <= last);
        // Removed patches leave intentional gaps in the numbering.
        if (!patches.length || first < 1 || last > max) return null;
        for (const b of patches) selected.add(b);
    }
    return allBuilds.filter(b => selected.has(b));
}

// Keep selections in the URL so a model switch or a bookmark reuses the same view.
const controls = ["filter", "benchmark", "evidence", "patches", "search"];
function saveFilters() {
    for (const id of controls) {
        const el = $("#" + id);
        const value = el.value.trim();
        if (!value || (el.tagName === "SELECT" && value === "all")) url.searchParams.delete(id);
        else url.searchParams.set(id, value);
    }
    if ($("#priority").ariaPressed === "true") url.searchParams.set("priority", "1");
    else url.searchParams.delete("priority");
    if ($("main").classList.contains("fit")) url.searchParams.set("fit", "1");
    else url.searchParams.delete("fit");
    if (location.protocol !== "file:" && location.href !== url.href) history.replaceState(null, "", url);
}

function render() {
    const group = $("#filter").value, suite = $("#benchmark").value;
    const visible = keys.filter(k => {
        if (suite !== "all" && suiteFor[k] !== suite) return false;
        if (group === "throughput") return !metrics[k][4] || metrics[k][4] === "tok/s";
        return group === "all" || metrics[k][3].split(" ").includes(group);
    });
    const selection = selectPatches($("#patches").value);
    $("#patches").setAttribute("aria-invalid", String(!selection));
    $("#patch-help").hidden = !!selection;
    if (selection) selectedBuilds = selection;
    else $("#patch-help").textContent = "Showing the last valid selection. Enter available patch numbers or ascending ranges, e.g. 1–5, 9, 31.";
    const query = $("#search").value.trim().toLowerCase();
    builds = query ? selectedBuilds.filter(b => b.title.toLowerCase().replaceAll(" · ", " ").includes(query)) : selectedBuilds;
    if ($("#priority").ariaPressed === "true") builds = builds.filter(b => priorities.has(b.patch));
    const confirmedOnly = $("#evidence").value === "confirmed";
    builds = builds.map(b => scoreBuild(b, confirmedOnly));
    $("#scope").textContent = confirmedOnly ? "Confirmed changes" : "Observed changes · includes exploratory runs";
    if (qwen && rtx && allBuilds.some(b => b.tests.length)) {
        $("#scope").textContent += " · Paired runs on rentals";
    }
    $(".legend .trend").hidden = confirmedOnly;
    const empty = !visible.length || !builds.length;
    $("#empty").hidden = !empty;
    $("#empty").textContent = !builds.length ? "No patch labels match the selection." :
        suite !== "all" && !keys.some(k => suiteFor[k] === suite) ?
            "No " + suites[suite][0] + " data for " + name + "." : "No metrics match both filters. Change either menu or select Reset.";
    $("main").classList.toggle("empty", empty);
    saveFilters();
    const saved = viewport.scrollLeft, position = overview.scrollLeft;
    chart.replaceChildren();
    overview.replaceChildren();
    chart.style.setProperty("--columns", builds.length);
    const head = add(chart, "div", "", "row head");
    head.setAttribute("role", "row");
    const corner = add(head, "div", "Speed gain", "corner");
    corner.setAttribute("role", "columnheader");
    add(corner, "small", "Median · Metrics");
    add(corner, "small", "Column · Median gain\nCell · Benchmark change", "compact");
    builds.forEach((b, i) => addColumn(head, b, i));
    add(head, "div", "Per run", "method-head");
    const coverage = { ready: 0, total: 0 };
    const ctx = activeContext();
    for (const run of invocationGroups(visible, builds, ctx)) {
        run.time = typicalTime(run, ctx);
        for (const key of run.keys) addMetric(key, coverage, run);
    }
    const n = builds.filter(b => b.patch).length;
    $("#count").textContent = n + (n === 1 ? " patch" : " patches") + " · " +
        visible.length + (visible.length === 1 ? " metric" : " metrics");
    if (coverage.total) {
        $("#count").textContent += ` · ${coverage.ready}/${coverage.total} routine cells with 5 pairs`;
    }
    $("#inspect").textContent = confirmedOnly && !chart.querySelector(".delta")
        ? "No confirmed changes in this selection. Measurements remain visible." : hint;
    fitColumns();
    overview.scrollLeft = position;
    viewport.scrollTop = 0;
    viewport.scrollLeft = saved;
    markWindow();
}

// Use whole columns at the left and right edges, including narrow screens.
function availableWidth() {
    return viewport.clientWidth - $(".corner").offsetWidth - $(".method-head").offsetWidth;
}

function fitColumns() {
    if ($("main").classList.contains("empty")) return;
    const width = availableWidth();
    const fit = $("main").classList.contains("fit");
    $("main").classList.toggle("spacious", fit && width / builds.length >= 85);
    const count = fit ? builds.length : Math.max(1, Math.round(width / (innerWidth <= 760 ? 88 : 102)));
    const col = Math.max(fit ? 18 : 64, width / Math.min(count, builds.length));
    chart.style.setProperty("--col", col + "px");
    const height = (viewport.clientHeight - $(".head").offsetHeight) / (chart.childElementCount - 1);
    const rowHeight = fit ? Math.max(26, Math.min(86, Math.floor(height))) : 80;
    $("main").classList.toggle("annotate", col >= 85 && rowHeight >= 76);
    chart.style.setProperty("--height", rowHeight + "px");
    $("main").classList.toggle("compact-values", fit && col >= 155 && rowHeight >= 32 && rowHeight < 76);
    // The line spans a responsive grid. Keep the points circular at every zoom.
    const radius = fit && rowHeight < 60 ? 2.7 : 4;
    chart.style.setProperty("--point-scale", "scale(" + 25 * radius / col + ", " + 20 * radius / rowHeight + ")");
}

function markWindow() {
    if ($("main").classList.contains("empty")) return;
    const left = viewport.scrollLeft;
    const width = availableWidth();
    const step = $(".column").getBoundingClientRect().width;
    if (overview.scrollWidth > overview.clientWidth) {
        const fraction = left / Math.max(1, viewport.scrollWidth - viewport.clientWidth);
        overview.scrollLeft = fraction * (overview.scrollWidth - overview.clientWidth);
    }
    [...overview.children].forEach((btn, i) => {
        btn.classList.toggle("visible", (i + 1) * step > left + 1 && i * step < left + width - 1);
    });
}

function visibleBuild(row) {
    return row.kind !== "dropped" && !row.change.startsWith("Retest|") &&
        (row.kind !== "release" || patchId(row));
}

function load(texts) {
    runFiles.clear();
    const [timeline, ...tables] = texts.map((text, i) => csv(text, files[i]));
    if (!timeline.length) {
        $("#status").textContent = "No verified results yet for " + name + " on " + device.text + ".";
        const other = new URL(url);
        other.searchParams.set("device", rtx ? "spark" : "rtx6000");
        $("#alternative").href = other.href;
        $("#alternative").textContent = rtx ? "Check DGX Spark" : "Check RTX PRO 6000";
        $("#pending").hidden = false;
        $("#manual").hidden = true;
        return;
    }
    const effects = tables.flat();
    keys = Object.keys(suiteFor).filter(k => Object.hasOwn(timeline[0], k));
    if (!keys.length) throw new Error("No benchmark columns found");
    const previous = {};
    // Only displayed builds can serve as trend baselines.
    allBuilds = timeline
        .filter(visibleBuild)
        .map((row, position) => ({ ...build(row, effects, previous), position }));
    selectedBuilds = allBuilds;
    const benchmark = $("#benchmark");
    benchmark.options.length = 1;
    for (const [id, [name]] of Object.entries(suites)) {
        if (keys.some(k => suiteFor[k] === id) || url.searchParams.get("benchmark") === id) {
            benchmark.add(new Option(name + " only", id));
        }
    }
    for (const id of controls) {
        const el = $("#" + id);
        el.value = url.searchParams.get(id) || "";
        if (el.tagName === "SELECT" && !el.value) el.value = "all";
    }
    $("#priority").ariaPressed = String(url.searchParams.get("priority") === "1");
    setFit(url.searchParams.get("fit") === "1");
    $("#collapse").hidden = $("main").hidden = false;
    $("#load").hidden = true;
    render();
    $("#latest").click();
}

function showError(error) {
    $("main").hidden = true;
    $("#load").hidden = $("#manual").hidden = false;
    $("#status").textContent = error.message;
}

function applyTheme() {
    const theme = $("#theme").value;
    document.documentElement.dataset.theme = theme;
    $('meta[name="theme-color"]').content = getComputedStyle(document.documentElement).backgroundColor;
}
try {
    const saved = localStorage.getItem("clawma-theme");
    if (Array.from($("#theme").options).some(option => option.value === saved)) $("#theme").value = saved;
} catch { /* Storage can be disabled for local files. */ }
applyTheme();
$("#theme").onchange = () => {
    applyTheme();
    try { localStorage.setItem("clawma-theme", $("#theme").value); } catch { /* This visit only. */ }
};
$("#collapse").onclick = event => {
    const collapsed = document.body.classList.toggle("collapsed");
    const button = event.currentTarget;
    button.setAttribute("aria-expanded", String(!collapsed));
    button.title = collapsed ? "Show header" : "Hide header";
    button.setAttribute("aria-label", button.title);
    fitColumns();
    markWindow();
};
$("#help").onclick = () => $("#guide").showModal();
$("#start").onclick = () => viewport.scrollLeft = overview.scrollLeft = 0;
$("#latest").onclick = () => {
    viewport.scrollLeft = viewport.scrollWidth;
    overview.scrollLeft = overview.scrollWidth;
};
$("#evidence").onchange = $("#benchmark").onchange = $("#filter").onchange = render;
$("#patches").oninput = $("#search").oninput = render;
$("#priority").onclick = () => {
    $("#priority").ariaPressed = String($("#priority").ariaPressed !== "true");
    render();
};
$("#reset").onclick = () => {
    $("#priority").ariaPressed = "false";
    $("#evidence").value = $("#benchmark").value = $("#filter").value = "all";
    $("#patches").value = $("#search").value = "";
    render();
    $("#latest").click();
};
function setFit(fit) {
    $("main").classList.toggle("fit", fit);
    $("#fit").setAttribute("aria-pressed", fit);
    $("#fit").textContent = fit ? "Exit fit" : "Fit all";
}
$("#fit").onclick = () => {
    const fit = !$("main").classList.contains("fit");
    setFit(fit);
    saveFilters();
    viewport.scrollTop = 0;
    fitColumns();
    if (!fit) $("#latest").click();
};
viewport.onscroll = markWindow;
chart.onmouseleave = () => $("#inspect").textContent = hint;
window.onresize = () => {
    if ($("main").hidden) return;
    const atEnd = viewport.scrollLeft + viewport.clientWidth >= viewport.scrollWidth - 1;
    fitColumns();
    if (atEnd) viewport.scrollLeft = viewport.scrollWidth;
    markWindow();
};
$("#names").textContent = files.join(" · ");
for (const name of files) {
    add(add($("#sources"), "li"), "a", name).href = dataDir + name;
}

$("#files").onchange = async event => {
    const selection = [...event.target.files];
    const localNotes = selection.find(file => ["PATCHES.md", "PATCHES.txt"].includes(file.name));
    notesRequest = localNotes?.text().then(indexNotes);
    try {
        load(await Promise.all(files.map(name => {
            const file = selection.find(f => f.name === name);
            if (!file) throw new Error("Missing " + name);
            return file.text();
        })));
    } catch (error) { showError(error); }
};

if (url.searchParams.has("patch")) {
    showPatchPage(url.searchParams.get("patch"));
} else if (location.protocol === "file:") {
    showError(new Error("Open the saved measurements"));
} else {
    Promise.all(files.map(async name => {
        const res = await fetch(dataDir + name, { cache: "no-store" });
        if (!res.ok) throw new Error(`Could not read ${name} (HTTP ${res.status})`);
        return res.text();
    })).then(load).catch(showError);
}
