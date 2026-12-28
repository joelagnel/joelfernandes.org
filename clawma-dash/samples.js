"use strict";

// Read run-level data only for the selected cell. A new backfill round may
// have arrived since the page loaded, so check both endpoints before plotting.
const runFiles = new Map();
function readRuns(file, required = ["round"], dir = dataDir) {
    const path = dir + file;
    if (!runFiles.has(path)) {
        const local = [...document.querySelector("#files").files].find(f => f.name === file);
        const text = local ? local.text() : fetch(path, { cache: "no-store" }).then(response => {
            if (!response.ok) throw new Error(file);
            return response.text();
        });
        runFiles.set(path, text.then(data => csv(data, file, required)).catch(error => {
            runFiles.delete(path);
            throw error;
        }));
    }
    return runFiles.get(path);
}

function summarize(values) {
    const sorted = [...values].sort((a, b) => a - b);
    const n = sorted.length;
    const mean = sorted.reduce((sum, x) => sum + x, 0) / n;
    const variance = n < 2 ? null : sorted.reduce((sum, x) => sum + (x - mean) ** 2, 0) / (n - 1);
    function percentile(p) {
        const i = (n - 1) * p;
        const a = Math.floor(i);
        return sorted[a] + (sorted[Math.ceil(i)] - sorted[a]) * (i - a);
    }
    return { mean, median: percentile(.5), variance, sd: variance === null ? null : Math.sqrt(variance),
        min: sorted[0], q1: percentile(.25), q3: percentile(.75), max: sorted[n - 1] };
}

function runNumber(x) {
    if (x == null) return "—";
    if (x !== 0 && Math.abs(x) < .0001) return x.toExponential(3);
    return x.toLocaleString("en-US", { maximumFractionDigits: Math.abs(x) < 1 ? 6 : 3 });
}

function runContext(model, rtx, dir) {
    return { model, rtx, qwen: model === "qwen4", dir };
}
const activeContext = () => runContext(model, rtx, dataDir);

const archiveFile = "spark-archived-runs.csv";
const indexedBiasFile = "spark-indexed-bias.csv";
function sampleFile(id, key, {model, rtx, qwen}, paired = false) {
    // The confirmation has its own #34 controls. Leave the historical column alone.
    if (!rtx && model === "inkling" && id === "35") return indexedBiasFile;
    if (qwen && !rtx && ((id === "day0" && ["c1", "c1ttft", "out", "agent", "attft"].includes(key)) ||
        (+id < 30 && ["c4", "n4"].includes(key)) ||
        (id === "19" && commandFor[key] === "wiki"))) return archiveFile;
    if (rtx && qwen && id === "34" && !paired) {
        const geometric = ["pp_np4", "c1"].includes(key);
        return geometric ? "rtx6000-arenas-confirm.csv" :
            ["n4", "c4"].includes(key) ? "rtx6000-arenas.csv" : "rtx6000-baseline.csv";
    }
    return rtx ? "rtx6000-cumulative.csv" : !qwen ? "spark-cumulative.csv" :
        key === "pp_np4" ? "spark-cold-np4.csv" : +id >= 30 || ["ppl512", "kld512", "top512"].includes(key)
        ? "spark-patches-30-34.csv" : "spark-cumulative-01-29.csv";
}

async function cellRuns(b, key, test, {model, rtx, qwen, dir} = activeContext()) {
    const reference = b.row.kind === "reference";
    const id = b.row.change === "Day 0|MTP" ? "day0" : b.patch || (b.title.startsWith("Upstream") ? "0" : "");
    if (reference) {
        if (!rtx && ["n4", "c4"].includes(key)) return { single: true };
        const np4 = !rtx && key === "pp_np4";
        const file = rtx ? "rtx6000-hyperflare.csv" :
            np4 ? "spark-34-hyperflare-np4.csv" : "spark-single-sessions.csv";
        const rows = (await readRuns(file, rtx || np4 ? ["round"] : ["run"], dir)).filter(r => np4 || (r[key] && (!r.engine || r.engine === "hyperflare-0.7.9")));
        return { file, host: qwen && rtx ? "Dell" : "", geometric: np4, rows: rows.map(r => ({ round: r.round || r.run, after: number(np4 ? r.before : r[key]) })) };
    }
    if (!id) return null;
    const file = sampleFile(id, key, {model, rtx, qwen}, !!test);
    if (file === archiveFile) {
        const entries = await readRuns(file, ["patch", "benchmark", "seconds", key], dir);
        const rows = entries.filter(r => r.patch === id && r.benchmark === commandFor[key]);
        if (rows.length !== 1) return null;
        const r = rows[0];
        // The early published summaries rounded throughput to one or three decimals.
        const precision = id === "day0" ? (key.endsWith("ttft") ? 0 : 1) :
            ["0", "1", "5"].includes(id) ? 1 : ["kld512", "ppl512"].includes(key) ? 6 : 3;
        return { file, archived: true, dayZero: id === "day0", rows: [{round: r.round, seconds: +r.seconds,
            after: +number(r[key]).toFixed(precision)}] };
    }
    // The historical Dell control has no paired predecessor.
    if (rtx && qwen && file !== "rtx6000-cumulative.csv") {
        const geometric = ["pp_np4", "c1"].includes(key);
        const rows = (await readRuns(file, ["round"], dir)).filter(r => r.metric === key);
        let residency;
        if (rows.length && rows.every(r => r.source === "warm-ple")) {
            const tests = await readRuns("rtx6000-ple-inference.csv", ["metric", "before", "after", "adjusted"], dir);
            residency = tests.find(r => r.metric === key);
        }
        return { file, host: "Dell", geometric, residency,
            rows: rows.map(r => ({ round: r.round, after: number(r.value ?? r.before) })) };
    }
    const parent = test?.design.match(/, (upstream|\d+) → (\d+)\./);
    const prior = parent && parent[2] === id ? (parent[1] === "upstream" ? "0" : parent[1]) : "";
    if (test && !prior) return null;
    const data = (await readRuns(file, ["round"], dir)).filter(r => r[key]);
    const edition = rtx && qwen ? data[0]?.edition : undefined;
    if (rtx && qwen && (!["Workstation", "Server"].includes(edition) ||
        data.some(r => r.edition !== edition))) throw new Error("Inconsistent RTX edition");
    const controls = new Map(data.filter(r => r.patch === prior).map(r => [r.round, number(r[key])]));
    const rows = data.filter(r => r.patch === id && (!prior || controls.has(r.round)))
        .map(r => ({ round: r.round, before: controls.get(r.round), after: number(r[key]) }));
    return { file, rows, edition, geometric: file === indexedBiasFile, control: prior === "0" ? "Upstream" : prior && "#" + prior };
}

function checkRuns(series, value, test) {
    const {rows, control, geometric} = series;
    if (!rows.length || new Set(rows.map(r => r.round)).size !== rows.length) return false;
    function matches(field, expected) {
        const xs = rows.map(r => r[field]);
        const mean = xs.reduce((sum, v) => sum + (geometric ? Math.log(v) : v), 0) / rows.length;
        return Math.abs((geometric ? Math.exp(mean) : mean) - expected) <= 1e-7;
    }
    return matches("after", value) && (!control || matches("before", number(test.before)));
}

function samplePlot(body, groups, unit) {
    const lo = Math.min(...groups.map(g => g.stats.min));
    const hi = Math.max(...groups.map(g => g.stats.max));
    const scale = v => lo === hi ? 308 : 88 + 440 * (v - lo) / (hi - lo);
    const height = 60 * groups.length + 26;
    const svg = draw(body, "svg", { viewBox: "0 0 552 " + height, class: "sample-plot", role: "img",
        "aria-label": "Distribution in " + unit + ". Exact statistics and individual runs below." });
    const line = (x1, y1, x2, y2, stroke, thick = 1.5) =>
        draw(svg, "line", { x1, y1, x2, y2, stroke, "stroke-width": thick });
    for (const [i, { label, values, stats }] of groups.entries()) {
        const y = 28 + i * 60;
        const color = i ? "var(--teal)" : "var(--blue)";
        draw(svg, "text", { x: 4, y: y + 5, fill: color }).textContent = label;
        if (values.length > 1) {
            line(scale(stats.min), y, scale(stats.max), y, color);
            for (const end of [stats.min, stats.max]) line(scale(end), y - 5, scale(end), y + 5, color);
            draw(svg, "rect", { x: scale(stats.q1), y: y - 10, width: scale(stats.q3) - scale(stats.q1),
                height: 20, fill: i ? "var(--gain-1)" : "var(--agent-bg)", stroke: color });
            line(scale(stats.median), y - 12, scale(stats.median), y + 12, color, 3);
        }
        for (const [j, value] of values.entries()) {
            const dot = draw(svg, "circle", { cx: scale(value), cy: y + 20 + (j % 2) * 4, r: 3.8,
                fill: color, stroke: "var(--panel)", "stroke-width": 1 });
            draw(dot, "title", {}).textContent = label + " · " + runNumber(value) + " " + unit;
        }
    }
    for (const v of lo === hi ? [lo] : [lo, hi]) {
        draw(svg, "text", { x: scale(v), y: height - 3, "text-anchor": lo === hi ? "middle" :
            v === lo ? "start" : "end", fill: "var(--muted)" }).textContent = runNumber(v);
    }
}

function sampleTable(parent, labels) {
    const table = add(add(parent, "div", "", "table-scroll"), "table");
    const head = add(add(table, "thead"), "tr");
    for (const title of labels) add(head, "th", title).scope = "col";
    return add(table, "tbody");
}

function elapsed(seconds, exact = false) {
    if (!Number.isFinite(seconds) || seconds <= 0) return "—";
    const s = exact ? seconds : Math.round(seconds);
    const rest = s % 60;
    return s < 60 ? s + "s" : Math.floor(s / 60) + "m " + (rest < 10 ? "0" : "") + rest + "s";
}

const benchTokens = { pp512: 512, pp1024: 1024, pp4: 4096, pp8: 8192 };
const commandFor = {
    c1: "speed", c1ttft: "speed", c4: "c4", n4: "n4", pp: "cold", pp_np4: "np4",
    pp512: "bench", pp1024: "bench", pp4: "bench", pp8: "bench",
    kld512: "wiki", ppl512: "wiki", top512: "wiki",
    agent: "agent", out: "agent", attft: "agent", save: "agent", restore: "agent",
};
const commandNames = {
    agent: "AgentPerf ×1", n4: "AgentPerf ×4", speed: "SpeedBench C1", c4: "SpeedBench C4",
    cold: "Cold prefill NP1", np4: "Cold prefill NP4", bench: "llama-bench", wiki: "WikiText-2",
};

function timingFile(ctx) {
    return (ctx.rtx ? "rtx6000" : "spark") + "-elapsed.csv";
}

function readTimes(ctx) {
    return readRuns(timingFile(ctx), ["series", "patch", "round", "benchmark", "seconds"], ctx.dir).catch(() => []);
}

// Use only Clawma runs from the selected columns. Keep the reference,
// alternate controls and separate confirmation experiments out of the median.
function timingSources(key, selected, ctx) {
    const sources = new Map();
    for (const b of selected) {
        if (!b.row[key] || b.row.kind === "reference") continue;
        const id = b.patch || (b.title.startsWith("Upstream") ? "0" : "");
        if (id) sources.set(id, sampleFile(id, key, ctx, !!b.row[key + "_delta"]).slice(0, -4));
    }
    return sources;
}

// Same command and same run series for every selected build. For example,
// the Dell Qwen4 control reports C1 speed and TTFT from different sweeps.
function invocationGroups(fields, selected, ctx) {
    const groups = new Map();
    for (const key of fields) {
        const kind = commandFor[key];
        const sources = timingSources(key, selected, ctx);
        const id = JSON.stringify([kind, ...sources]);
        if (!groups.has(id)) groups.set(id, { kind, sources, keys: [] });
        groups.get(id).keys.push(key);
    }
    return groups.values();
}

async function typicalTime({kind, sources}, ctx) {
    if (!sources.size) return;
    let entries = await readTimes(ctx);
    if ([...sources.values()].includes(archiveFile.slice(0, -4))) {
        const archived = await readRuns(archiveFile, ["series", "patch", "benchmark", "seconds"], ctx.dir).catch(() => []);
        entries = entries.concat(archived);
    }
    const seconds = entries.filter(r => r.benchmark === kind && sources.get(r.patch) === r.series && +r.seconds > 0)
        .map(r => +r.seconds);
    if (!seconds.length) return;
    const duration = summarize(seconds).median;
    const median = elapsed(duration);
    const summary = commandNames[kind] + " · Clawma median " + elapsed(duration, true) + " per run across " + seconds.length +
        " timed invocation" + (seconds.length === 1 ? "" : "s") + " in the selection. Includes warmups. Excludes server startup.";
    return {median, summary, duration};
}

const durationScale = "Green under 1 min · Orange 1 to under 5 min · Red 5 min or more · Dash unavailable.";
const noTiming = "Command time unavailable for this selection.";

function addDurationClock(parent, seconds, description) {
    const pace = !seconds ? "unknown" : seconds < 60 ? "quick" : seconds < 300 ? "intermediate" : "slow";
    const clock = draw(parent, "svg", { viewBox: "0 0 24 24", class: "duration-clock", "data-pace": pace,
        fill: "currentColor", "stroke-linecap": "round", "aria-hidden": true });
    draw(clock, "path", { d: "M1 6Q2 0 8 2ZM16 2Q22 0 23 6ZM7 19L5 22M17 19L19 22",
        stroke: "currentColor", "stroke-width": 1.8 });
    draw(clock, "circle", { cx: 12, cy: 12.5, r: 9.5 });
    const angle = { quick: -120, intermediate: 0, slow: 120, unknown: 0 }[pace];
    draw(clock, "path", { d: pace === "unknown" ? "M8 12.5h8" : "M12 12.5v-6",
        transform: `rotate(${angle} 12 12.5)`, stroke: "var(--panel)", "stroke-width": 2.8 });
    parent.title = description + " " + durationScale;
    parent.setAttribute("aria-description", parent.title);
}

// Join by series as well as build and round. The patch 29 controls, for
// example, came from two separate sweeps. Never borrow a time from the other.
async function attachTimes(series, key, ctx, patch) {
    const kind = commandFor[key];
    series.benchmark = commandNames[kind];
    if (series.archived) {
        series.timeFile = archiveFile;
        return;
    }
    if (!kind) return;
    const file = timingFile(ctx);
    const entries = await readTimes(ctx);
    const source = series.file.replace(/\.csv$/, "");
    const prior = series.control === "Upstream" ? "0" : series.control?.slice(1);
    for (const entry of entries) {
        if (entry.series !== source || entry.benchmark !== kind || !(+entry.seconds > 0)) continue;
        const row = series.rows.find(r => r.round === entry.round);
        if (!row) continue;
        if (entry.patch === patch) {
            row.seconds = +entry.seconds;
            if (+entry.startup_s > 0) row.startup = +entry.startup_s;
        } else if (entry.patch === prior) row.parentSeconds = +entry.seconds;
    }
    series.timeFile = file;
    // A single-client session runs three commands. Only use the profiled
    // interval from the matching command and the same set of paired rounds.
    const phases = { speed: ["speed_profile_s", "10 requests"], agent: ["agent_turns_s", "168 turns"],
        cold: ["cold_profile_s", "12 requests"] };
    if (phases[kind] && ["spark-cumulative-01-29", "spark-patches-30-34", "spark-single-sessions",
        "spark-cumulative", "rtx6000-cumulative"].includes(source)) {
        const profile = file.replace("-elapsed", "-serving-times");
        const [field, label] = phases[kind];
        const data = await readRuns(profile, ["series", "patch", "round", field], ctx.dir).catch(() => []);
        const seconds = [];
        for (const row of series.rows) {
            const matches = data.filter(r => r.series === source && r.patch === patch && r.round === row.round);
            if (matches.length !== 1 || +matches[0][kind + "_command_s"] !== row.seconds) return;
            const value = +matches[0][field];
            if (!(value > 0 && value <= row.seconds + 1)) return;
            seconds.push(value);
        }
        series.measured = { file: profile, label, seconds: summarize(seconds).median };
        return;
    }
    if (kind === "np4" && ["rtx6000-cumulative", "spark-cumulative", "spark-cold-np4"].includes(source)) {
        const requests = file.replace("-elapsed", "-cold-np4-requests");
        const data = await readRuns(requests, ["patch", "round", "phase_ns", "input_tokens", "ttft_ms"], ctx.dir).catch(() => []);
        const durations = [], waits = [];
        for (const row of series.rows) {
            const batch = data.filter(r => r.patch === patch && r.round === row.round);
            if (batch.length !== 12 || new Set(batch.map(r => r.session_id)).size !== 12) return;
            const ns = +batch[0].phase_ns;
            const tokens = batch.reduce((sum, r) => sum + +r.input_tokens, 0);
            if (!Number.isSafeInteger(ns) || ns <= 0 || !Number.isSafeInteger(tokens) ||
                batch.some(r => +r.phase_ns !== ns || !(+r.ttft_ms > 0)) ||
                Math.abs(tokens * 1e9 / ns - row.after) > 1e-6) return;
            durations.push(ns / 1e9);
            waits.push(summarize(batch.map(r => +r.ttft_ms)).median);
        }
        series.np4 = { file: requests, seconds: summarize(durations).median, ttft: summarize(waits).median };
        if (ctx.model === "inkling") {
            const log = file.replace("-elapsed", "-np4-retries");
            const fields = ["patch", "round", "excluded_command_s", "accepted_command_s", "accepted_measured_s"];
            const retries = await readRuns(log, fields, ctx.dir).catch(() => []);
            const excluded = retries.filter(r => r.patch === patch && rowsMatch(r));

            function rowsMatch(retry) {
                return series.rows.some((row, i) => row.round === retry.round &&
                    row.seconds === +retry.accepted_command_s && durations[i] === +retry.accepted_measured_s);
            }
            if (excluded.length && excluded.every(r => +r.excluded_command_s > 0)) {
                const seconds = excluded.reduce((sum, r) => sum + +r.excluded_command_s, 0);
                series.retries = { file: log, patch, count: excluded.length, seconds };
            }
        }
        return;
    }
    if (kind !== "bench" || source === "spark-10-threshold") return;

    // Only show a size breakdown for the exact runs behind this score.
    // New command results can arrive before their repetition timings.
    const sampleFile = file.replace("-elapsed", "-bench-samples");
    const columns = ["series", "patch", "round", "tokens", "ns1", "ns2", "ns3"];
    const samples = await readRuns(sampleFile, columns, ctx.dir).catch(() => []);
    const tokens = benchTokens[key];
    const totals = [];
    for (const row of series.rows) {
        const matches = samples.filter(s => s.series === source && s.patch === patch &&
            s.round === row.round && +s.tokens === tokens);
        if (matches.length !== 1) return;
        const s = matches[0];
        const ns = [+s.ns1, +s.ns2, +s.ns3];
        if (!ns.every(t => Number.isSafeInteger(t) && t > 0)) return;
        const rate = summarize(ns.map(t => tokens * 1e9 / t)).mean;
        if (Math.abs(rate - row.after) > 1e-6) return;
        totals.push((ns[0] + ns[1] + ns[2]) / 1e6);
    }
    series.prompt = { tokens, ms: summarize(totals).median, file: sampleFile };
}

function showTimes(body, series) {
    const { rows, benchmark } = series;
    const seconds = rows.map(r => r.seconds).filter(Number.isFinite);
    if (!seconds.length) {
        add(body, "small", "Benchmark time unavailable for these runs.", "run-time");
        return;
    }
    const stats = summarize(seconds);
    const timing = add(body, "div", "", "run-time");
    timing.dataset.median = stats.median;
    const parts = [benchmark, "≈ " + elapsed(stats.median) + (seconds.length > 1 ? " median per run" : " per run")];
    if (stats.min !== stats.max) parts.push(elapsed(stats.min) + " – " + elapsed(stats.max));
    if (seconds.length !== rows.length) parts.push(seconds.length + "/" + rows.length + " timed");
    add(timing, "strong", parts.join(" · "));
    const setup = rows.map(r => r.startup).filter(Number.isFinite);
    const note = setup.length ? " Server startup took about " + elapsed(summarize(setup).median) + " extra per session." : "";
    if (series.prompt) {
        const {tokens, ms} = series.prompt;
        add(timing, "small", "Full command includes warmups. 3 measured repetitions × " +
            runNumber(tokens) + " tokens · " + runNumber(Math.round(ms)) + " ms total (median per run).");
    } else if (series.measured) {
        const {label, seconds} = series.measured;
        add(timing, "small", "Full command includes warmups. Measured time for " + label + " · " +
            seconds.toFixed(2) + " s" + (rows.length > 1 ? " median per run." : ".") + note);
    } else if (series.np4) {
        add(timing, "small", "Includes 4 warmups. The 12 measured requests took " +
            series.np4.seconds.toFixed(2) + " s with 4 clients. Median time to first token was " +
            runNumber(Math.round(series.np4.ttft)) + " ms." +
            (rows.length > 1 ? " Both are medians across runs." : "") + note);
        if (series.retries) {
            const {patch, count, seconds} = series.retries;
            add(timing, "small", "#" + patch + " also took " + seconds + " s for " + count +
                " incomplete attempt" + (count === 1 ? "" : "s") + ". Only complete runs count toward the score.", "retry-time");
        }
    } else {
        add(timing, "small", "Includes warmups. Metrics from the same command share this time." + note);
    }
}

// Omit both builds from the same round. Use the chart's ratio of means,
// keeping every valid run in the displayed score and the sign test.
function showSensitivity(body, rows) {
    const delta = pairs => {
        const sum = field => pairs.reduce((total, r) => total + r[field], 0);
        return 100 * (sum("after") / sum("before") - 1);
    };
    const full = delta(rows);
    const changes = rows.map(leftOut => delta(rows.filter(r => r !== leftOut)));
    if (!Number.isFinite(full) || !changes.every(Number.isFinite)) return;
    const low = Math.min(...changes), high = Math.max(...changes);
    const i = changes.reduce((best, x, index) =>
        Math.abs(x - full) > Math.abs(changes[best] - full) ? index : best, 0);
    const line = add(body, "p", "", "run-sensitivity");
    add(line, "strong", "Leaving out one pair at a time");
    if (percent(low) === percent(high)) {
        line.append(" gives " + percent(low) + " each time.");
    } else {
        line.append(" gives " + percent(low) + " to " + percent(high) + ". The largest shift comes from omitting round " +
            rows[i].round + " (" + percent(changes[i]) + ").");
    }
    add(line, "small", " All pairs count toward the score.");
}

function describeRuns(body, series, label, unit, lower, test, dir) {
    const { rows, control, file, geometric } = series;
    const n = rows.length;
    const groups = [];
    if (control) groups.push({ label: control, values: rows.map(r => r.before) });
    groups.push({ label, values: rows.map(r => r.after) });
    for (const group of groups) group.stats = summarize(group.values);
    const count = n + (control ? " pair" : " run") + (n === 1 ? "" : "s");
    const metadata = [count];
    if (series.host) metadata.push(series.host);
    if (series.edition) metadata.push(series.edition + " Edition rental");
    if (n < 5) metadata.push("Preliminary · fewer than 5 runs");
    if (control) {
        const wins = rows.filter(r => lower ? r.after < r.before : r.after > r.before).length;
        metadata.push(label + " better in " + wins + "/" + n);
        if (n === 1) metadata.push("One run per build");
    }
    metadata.push(geometric ? "Geometric mean plotted" : "Mean plotted");
    add(body, "p", metadata.join(" · "), "run-count");
    if (series.edition) {
        const note = add(body, "p", "Compare engines on one host under SpeedBench C1 → Info → Dell results. ");
        add(note, "a", "Host calibration").href = "./RECIPES.html#qwen4-backfill-on-rtx-pro-6000";
    }
    showTimes(body, series);
    if (series.dayZero) {
        const note = add(body, "p", "Historical run on 74e7f4465 with UD-Q4_K_XL and a Q4_K MTP head. " +
            "This single command is separate from the five-run upstream baseline. ");
        add(note, "a", "Original setup").href = "./BASELINE.html#single-request";
    } else if (series.archived) {
        add(body, "p", "Archived measurement from the original build and settings. " +
            "The score retains its published precision. This session is separate from the cumulative backfill.");
    }
    if (series.residency) {
        const note = add(body, "p", "The chart uses runs with the embedding rows cached in RAM. ", "residency");
        add(note, "a", "Cold and warm runs").href = dir + "rtx6000-ple-residency.csv";
        note.append(" · ");
        add(note, "a", "Earlier runs").href = dir + "rtx6000-ple-original.csv";
        note.append(" · ");
        add(note, "a", "Test method").href = "./TOOLS.html#embedding-table-cache";
    }
    for (const { label, stats } of groups) {
        if (stats.sd === null || stats.mean <= 0) continue;
        const relative = stats.sd / stats.mean;
        if (relative >= .10) {
            add(body, "p", "High variation for " + label + " · " + (100 * relative).toFixed(1) +
                "% relative standard deviation. Check individual runs before relying on the average.", "run-spread");
        }
    }
    const planned = test?.design?.match(/Pointwise 95% interval .*?Holm p = [\d.]+/);
    if (planned) {
        const verdict = test.evidence === "confirmed" ? "Confirmed" : "Inconclusive";
        add(body, "p", verdict + " · " + planned[0], "significance");
    } else if (series.residency) {
        const r = series.residency;
        add(body, "p", "Same build · cold vs warm embedding pages · " + n + " pairs. Geometric means " +
            runNumber(number(r.before)) + " → " + runNumber(number(r.after)) + " " + unit +
            ". Holm p = " + number(r.adjusted).toFixed(4) + ". This tests cache state only.", "significance");
    } else if (control && n > 1) {
        // Two-sided, exact binomial tail. Ties provide no directional evidence.
        const diffs = rows.map(r => r.after - r.before).filter(x => x !== 0);
        const m = diffs.length, positive = diffs.filter(x => x > 0).length;
        let term = 2 ** -m, tail = term;
        for (let j = 1; j <= Math.min(positive, m - positive); j++) {
            term *= (m - j + 1) / j;
            tail += term;
        }
        const result = m ? "Two-sided sign test p = " + Math.min(1, 2 * tail).toFixed(4) +
            " on " + m + " non-tied pairs. Unadjusted, assumes independent signs. Fixed run order can bias the result." :
            "All pairs tied. No directional test.";
        add(body, "p", "Exploratory · " + result, "significance");
    } else {
        add(body, "p", control ? "One pair cannot establish significance or estimate run-to-run variance." :
            "No matched comparison for this point. Statistical significance is unavailable.", "significance");
    }
    if (control && !geometric && n >= 3) showSensitivity(body, rows);
    samplePlot(body, groups, unit);
    if (n > 1) add(body, "small", "Each dot represents a run. The box spans the middle 50%, the line marks the median and whiskers reach the minimum and maximum.");
    const stats = sampleTable(body, ["Statistic", ...groups.map(g => g.label)]);
    for (const [field, title] of Object.entries({mean: "Mean", median: "Median", variance: "Sample variance",
        sd: "Std. deviation", min: "Min", q1: "25th percentile", q3: "75th percentile", max: "Max"})) {
        const row = add(stats, "tr");
        add(row, "th", title).scope = "row";
        for (const g of groups) {
            const value = g.stats[field];
            const td = add(row, "td", runNumber(value));
            td.dataset.stat = field;
            if (value != null) td.dataset.value = value;
        }
    }
    add(body, "small", "Values in " + unit + ". Variance uses squared units and divides by n − 1. Quartiles use linear interpolation.");
    const detail = add(body, "details");
    add(detail, "summary", "Individual runs and source data");
    const headings = control ? ["Round", control, label, "Change"] : ["Round", label];
    const timed = rows.some(r => r.seconds);
    if (timed) headings.push(control ? "Time · A / B" : "Time");
    const samples = sampleTable(detail, headings);
    for (const r of rows) {
        const tr = add(samples, "tr");
        add(tr, "th", r.round + (r.order ? " · " + r.order : "")).scope = "row";
        if (control) add(tr, "td", runNumber(r.before));
        add(tr, "td", runNumber(r.after));
        if (control) add(tr, "td", r.before ? percent((r.after / r.before - 1) * 100) : "—");
        if (timed) add(tr, "td", (control ? elapsed(r.parentSeconds) + " / " : "") + elapsed(r.seconds));
    }
    if (timed && series.timeFile !== file) {
        add(detail, "p", "Approximate command time from the original logs, to the nearest second. Server startup is separate." +
            (control ? " A is " + control + " and B is " + label + "." : ""));
        add(detail, "a", "Execution times (CSV)").href = dir + series.timeFile;
        detail.append(" · ");
    }
    if (series.prompt) {
        add(detail, "a", "Repetition times (CSV)").href = dir + series.prompt.file;
        detail.append(" · ");
    }
    if (series.measured) {
        add(detail, "a", "Measured times (CSV)").href = dir + series.measured.file;
        detail.append(" · ");
    }
    if (series.np4) {
        add(detail, "a", "Request times (CSV)").href = dir + series.np4.file;
        detail.append(" · ");
    }
    if (series.retries) {
        add(detail, "a", "Excluded attempts (CSV)").href = dir + series.retries.file;
        detail.append(" · ");
    }
    if (test?.design) add(detail, "p", test.design);
    add(detail, "a", file).href = dir + file;
}

async function addConfirmation(body, key, label, unit, dir) {
    const metric = {pp: "cold", pp4: "pp4096", pp8: "pp8192"}[key];
    if (!metric) return;
    const file = "spark-10-threshold.csv";
    const statsFile = "spark-10-inference.csv";
    const scores = await readRuns(statsFile, ["metric", "before", "after", "adjusted"], dir);
    const score = scores.find(r => r.metric === metric);
    const rows = (await readRuns(file, ["round"], dir)).filter(r => r.metric === metric).map(r => ({
        round: r.round, order: r.order, before: number(r.before), after: number(r.after),
    }));
    const series = { file, rows, control: "#9", geometric: true };
    if (rows.length !== 10 || !checkRuns(series, number(score.after), score)) throw new Error(file);
    const jump = add(body, "button", "Separate test · 10 pairs · " + percent(number(score.change)) + " ↓", "see-test");
    body.querySelector(".sample-score").after(jump);
    jump.onclick = () => body.querySelector("h3").scrollIntoView({block: "start"});
    add(body, "h3", "Separate randomized test · " + percent(number(score.change)));
    add(body, "p", "These fresh pairs tested the same two builds separately from the chart. " +
        (key === "pp" ? "This cold test ran before any replay. " : "") + "Holm correction covers six comparisons.");
    await attachTimes(series, key, runContext("qwen4", false, dir), "10");
    describeRuns(body, series, label, unit, false, {
        evidence: score.confirmed,
        design: "Pointwise 95% interval " + percent(number(score.lo)) + " to " +
            percent(number(score.hi)) + ". Holm p = " + number(score.adjusted).toFixed(4) + ".",
    }, dir);
    add(body, "a", "Randomization results").href = dir + statsFile;
}

async function showSamples(b, key, test) {
    test ||= comparisonAt(b, key, b.row[key]);
    const dialog = $("#samples");
    const [title, detail, , , unit = "tok/s"] = metrics[key];
    const lower = ["ms", "PPL", "nats"].includes(unit);
    const value = number(b.row[key]);
    const label = b.patch ? "#" + b.patch : b.row.change.split("|")[0];
    $("#sample-title").textContent = title + " · " + detail;
    const body = document.createElement("div");
    $("#sample-body").replaceChildren(body);
    add(body, "div", name + " · " + device.text + " · " + b.title, "sample-label");
    const headline = add(body, "p", "", "sample-score");
    const trend = b.trends[key];
    const comparison = test || trend;
    if (comparison?.before) add(headline, "span", runNumber(number(comparison.before)) + " → ");
    if (Number.isFinite(value)) add(headline, "strong", runNumber(value) + " " + unit);
    if (comparison?.change_pct) add(headline, "span", "  " + percent(number(comparison.change_pct)), "sample-change");
    if (trend && !test) add(body, "p", "Trend only · " + trend.design);
    add(body, "small", (lower ? "Lower" : "Higher") + " is better. Each sample is a full run of this metric.");
    dialog.showModal();
    dialog.scrollTop = 0;
    await showRunData(body, b, key, test, activeContext(), label, unit, lower);
}

async function showRunData(body, b, key, test, context, label, unit, lower) {
    const value = number(b.row[key]);
    const status = add(body, "p", "Reading run data…");
    try {
        const series = await cellRuns(b, key, test, context);
        if (series?.single) {
            status.textContent = "1 run · Preliminary. Variance and significance are unavailable.";
            const single = { rows: [{round: "1"}], file: "spark-single-sessions.csv" };
            await attachTimes(single, key, context, "hf");
            showTimes(body, single);
        } else if (!series || !series.rows.length) {
            status.textContent = "Summary only · Individual runs are unavailable. No variance or significance estimate.";
            if (test?.design) add(body, "p", test.design);
        } else if (!checkRuns(series, value, test)) {
            status.textContent = "The saved runs do not match this chart value. Refresh to load the latest comparison.";
        } else {
            status.remove();
            const patch = b.row.kind === "reference" ? "hf" : b.patch || "0";
            await attachTimes(series, key, context, patch);
            describeRuns(body, series, label, unit, lower, test, context.dir);
        }
    } catch {
        status.textContent = "Could not read the run file. Refresh or open the corresponding CSV with the dashboard files.";
    }
    if (context.qwen && !context.rtx && b.patch === "10") {
        try { await addConfirmation(body, key, label, unit, context.dir); }
        catch { add(body, "p", "The separate randomized test could not be loaded."); }
    }
    body.dataset.ready = "";
}

// The patch report uses the same timeline, matching rules and run panels as
// the heatmap. Other models are fetched only on the dedicated page.
async function patchDataset(id, modelOption, deviceOption) {
    const dir = "./" + modelOption.dataset.dir + "/";
    const ctx = runContext(modelOption.value, deviceOption.value === "rtx6000", dir);
    const sources = datasetFiles(ctx.model, ctx.rtx);
    const [timeline, ...effects] = await Promise.all(sources.map((file, i) =>
        readRuns(file, i ? ["patch", "change_pct"] : ["change", "kind"], dir)));
    const previous = {};
    const tests = effects.flat();
    for (const row of timeline.filter(visibleBuild)) {
        const b = build(row, tests, previous, Object.keys(metrics));
        if (b.patch !== id) continue;
        return { b, ctx, sources, modelOption, deviceOption };
    }
}

function patchMetric(b, key, ctx) {
    const [title, detail, , , unit = "tok/s"] = metrics[key];
    const lower = ["ms", "PPL", "nats"].includes(unit);
    const test = comparisonAt(b, key, b.row[key]);
    const comparison = test || b.trends[key];
    const change = number(comparison?.change_pct);
    const ref = ctx.rtx && ctx.model === "muse" ? "#34" : "BF16";
    const metric = key === "kld512" ? "KL vs " + ref : key === "top512" ? "Top-1 vs " + ref : title;
    return { key, title: metric + " · " + detail, unit, lower, test, comparison, change,
        gain: lower ? -change : change, shared: test && b.groups.includes(test) };
}

function renderResult(parent, dataset, metric, extent) {
    const {b, ctx} = dataset;
    const {key, title, unit, lower, test, comparison, change, gain, shared} = metric;
    const row = add(parent, "details", "", "result-line");
    row.dataset.key = key;
    row.id = parent.id + "-" + key;
    const summary = add(row, "summary");
    const caption = add(summary, "span", title, "result-name");
    add(caption, "small", unit + (lower ? " ↓" : " ↑"));
    const before = comparison?.before;
    add(summary, "span", before ? runNumber(number(before)) : "—");
    add(summary, "strong", runNumber(number(b.row[key])));
    const chart = add(summary, "span", "", "result-chart");
    if (Number.isFinite(gain)) {
        const bar = add(chart, "span");
        const width = 49 * Math.abs(gain) / extent;
        bar.style.width = width + "%";
        bar.style.left = (gain < 0 ? 50 - width : 50) + "%";
        bar.style.background = Math.abs(gain) < .5 ? "#8298ac" : gain > 0 ? "var(--gain-4)" : "var(--loss-4)";
    }
    const delta = add(summary, "strong", Number.isFinite(change) ? percent(change) : "—", "result-delta");
    delta.style.background = heat(gain);
    const panel = add(row, "div", "", "report-samples");
    const kind = shared ? "Patches " + test.patch : !test && comparison ? "Trend" :
        test?.evidence === "confirmed" ? "Confirmed" : test?.evidence === "inconclusive" ? "Inconclusive" :
        test ? "Exploratory" : "Value only";
    const mark = add(summary, "span", kind, "result-evidence");
    if (test?.design) add(panel, "p", test.design);
    if (!test && comparison) add(panel, "p", comparison.design + ". This is a trend across saved samples.");
    if (shared) add(panel, "p", "Shared comparison. These results include all patches in the range.");
    const result = add(panel, "div");
    add(result, "div", "", "sample-score");
    return showRunData(result, b, key, test, ctx, "#" + b.patch, unit, lower).then(() => {
        const n = result.querySelector(".run-count")?.textContent.split(" · ")[0];
        const seconds = Number(result.querySelector(".run-time")?.dataset.median);
        if (n) {
            add(mark, "small", n);
            add(metric.link, "small", n);
        }
        if (result.querySelector(".see-test")) add(mark, "small", "Separate test ↓");
        return seconds;
    });
}

function renderDevice(page, dataset, extent) {
    const {b, ctx, modelOption, deviceOption, sources, measurements} = dataset;
    const region = add(page, "section", "", "report-device");
    region.dataset.model = ctx.model;
    region.dataset.device = deviceOption.value;
    region.id = deviceOption.value + "-" + ctx.model;
    const top = add(region, "div", "", "report-top");
    add(top, "h2", modelOption.text);
    add(top, "strong", deviceOption.text);
    const parent = b.tests.map(t => t.design.match(/, (upstream|\d+) → (\d+)\./)).find(Boolean);
    if (parent) add(top, "span", parent[1] + " → " + parent[2]);
    const toolbar = add(top, "div");
    add(toolbar, "a", "Open chart").href = "?model=" + ctx.model + "&device=" + deviceOption.value +
        "&patches=" + b.patch + "&fit=1";
    const names = add(region, "div", "", "report-names");
    for (const text of ["Benchmark", "Before", "After", "Worse  ←  →  Better", "Change", "Evidence"]) add(names, "span", text);
    const tasks = [];
    const byKey = new Map(measurements.map(m => [m.key, m]));
    for (const group of invocationGroups(byKey.keys(), [b], ctx)) {
        const heading = add(region, "h3", commandNames[group.kind], "report-command");
        const rows = group.keys.map(key => renderResult(region, dataset, byKey.get(key), extent));
        tasks.push(Promise.all(rows).then(times => {
            const seconds = times.find(t => t > 0);
            add(heading, "span", seconds ? "≈ " + elapsed(seconds) + " / run" : "Time unavailable");
            addDurationClock(heading, seconds, seconds ?
                commandNames[group.kind] + " · Patch #" + b.patch + " median " + elapsed(seconds, true) +
                    " per run including warmups, excluding server startup." : "Command time unavailable for this patch.");
        }));
    }
    for (const [label, extras] of [["Additional tests", b.tests.filter(t => !measurements.some(m => m.test === t))],
        ["Separate retests", b.retests], ["Shared comparisons", b.groups.filter(t => !measurements.some(m => m.test === t))]]) {
        if (!extras.length) continue;
        const block = add(region, "details", "", "report-extra");
        add(block, "summary", label + " · " + extras.length);
        for (const t of extras) add(block, "p", [t.patch, t.metric, t.before + " → " + t.after + " " + t.unit,
            t.change_pct ? percent(number(t.change_pct)) : "", t.design].filter(Boolean).join(" · "));
    }
    const links = add(region, "div", "", "report-links");
    add(links, "span", "Source tables");
    for (const f of sources) add(links, "a", f).href = ctx.dir + f;
    return Promise.all(tasks);
}

function renderMatrix(page, datasets) {
    const box = add(page, "section", "", "compare-matrix");
    add(box, "h2", "Change by workload");
    add(box, "p", "Green means better, orange means worse. Gray is below 0.5%. Select a cell for the runs. " +
        "≈ marks a trend against an earlier sample. A dash means no comparison. Color shows effect size. Open a row to check significance.");
    const table = add(add(box, "div", "", "table-scroll"), "table");
    const header = add(add(table, "thead"), "tr");
    add(header, "th", "Benchmark");
    for (const ds of datasets) {
        const h = add(header, "th");
        h.scope = "col";
        const link = add(h, "a", ds.modelOption.text);
        link.href = "#" + ds.deviceOption.value + "-" + ds.ctx.model;
        add(link, "small", ds.deviceOption.text);
    }
    const body = add(table, "tbody");
    for (const key of Object.keys(suiteFor)) {
        const cells = datasets.map(ds => ds.measurements.find(m => m.key === key));
        if (!cells.some(Boolean)) continue;
        const row = add(body, "tr");
        const sample = cells.find(Boolean);
        const description = ["kld512", "top512"].includes(key) ? (key === "kld512" ? "KL divergence" : "Top-1 agreement") : sample.title;
        add(row, "th", description + (sample.lower ? " ↓" : " ↑")).scope = "row";
        cells.forEach((m, i) => {
            const td = add(row, "td");
            if (!m) {
                td.textContent = "—";
                return;
            }
            const ds = datasets[i];
            const prefix = m.shared ? m.test.patch + " · " : !m.test && m.comparison ? "≈ " : "";
            const link = add(td, "a", prefix + (Number.isFinite(m.change) ? percent(m.change) : "View"));
            m.link = link;
            link.href = "#" + ds.deviceOption.value + "-" + ds.ctx.model + "-" + key;
            link.style.background = heat(m.gain);
            link.title = ds.modelOption.text + " · " + ds.deviceOption.text + " · " + m.title;
            link.onclick = () => { document.getElementById(link.hash.slice(1)).open = true; };
        });
    }
}

async function showPatchPage(id) {
    const page = $("#patch-page");
    $("header").hidden = $("#load").hidden = true;
    page.hidden = false;
    const nav = add(page, "div", "", "report-top");
    const back = new URL(location.href);
    back.searchParams.delete("patch");
    add(nav, "a", "Back to chart").href = back.href;
    nav.append($("#theme"));
    const title = add(page, "h1", "Clawma · Patch " + id);
    title.id = "patch-heading";
    const status = add(page, "p", "Reading model and device measurements…");
    if (!/^\d{1,3}$/.test(id) || location.protocol === "file:") {
        status.textContent = "Select a measured patch on the hosted dashboard to compare all models.";
        return;
    }
    const notes = readNotes().catch(() => new Map());
    const tasks = [];
    const missing = [];
    for (const gpu of $("#device").options) {
        for (const m of $("#model").options) {
            tasks.push(patchDataset(id, m, gpu).catch(() => { missing.push(m.text + " · " + gpu.text); }));
        }
    }
    const datasets = (await Promise.all(tasks)).filter(Boolean);
    if (missing.length) add(page, "p", "Could not read " + missing.join(", ") + ". Reload to retry.");
    if (!datasets.length) {
        status.textContent = "No recorded measurements for this patch.";
        return;
    }
    const note = (await notes).get(id);
    const subject = note?.title.replace(/^TBD: /, "") || datasets[0].b.title;
    document.title = "Clawma · " + subject;
    title.textContent = "Patch " + id + " · " + subject;
    status.remove();
    if (note?.what) noteText(add(page, "p", "", "report-what"), note.what);
    const meta = add(page, "div", "", "report-links");
    if (note) noteText(meta, note.author + (note.source === "none (Clawma)" ? "" : " · " + note.source));
    if (note?.priority) {
        const box = add(page, "div", "", "report-highlight");
        priorityNote(box, note.priority);
    }
    add(meta, "a", "Patch notes").href = "./PATCHES.html";
    if (note) fullNotes(page, note);
    for (const ds of datasets) {
        ds.measurements = Object.keys(suiteFor).filter(k => ds.b.row[k]).map(k => patchMetric(ds.b, k, ds.ctx));
    }
    renderMatrix(page, datasets);
    const extent = Math.max(1, ...datasets.flatMap(ds => ds.measurements.map(m => Math.abs(m.gain) || 0)));
    add(page, "p", "Each row compares the same workload on one device. Changes keep their original sign. " +
        "Bars point right for improvements and left for regressions. The scale spans ±" + extent.toFixed(2) + "%. " +
        "Open a row for its baseline, distribution and individual runs. Trends and shared tests cannot isolate this patch.", "report-guide");
    await Promise.all(datasets.map(ds => renderDevice(page, ds, extent)));
    const toggle = add(nav, "button", "Expand all metrics");
    toggle.onclick = () => {
        const rows = [...page.querySelectorAll(".result-line")];
        const expand = toggle.textContent === "Expand all metrics";
        for (const row of rows) row.open = expand;
        toggle.textContent = expand ? "Collapse metrics" : "Expand all metrics";
    };
    add(nav, "button", "Print / Save PDF").onclick = () => window.print();
    page.dataset.ready = "";
    const target = document.getElementById(location.hash.slice(1));
    if (target && page.contains(target)) {
        if (target.matches(".result-line")) target.open = true;
        target.scrollIntoView();
    }
}
