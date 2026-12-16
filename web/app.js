"use strict";

const view = document.getElementById("view");
const VERDICT = {
  likely_fake: { tone: "--fake", word: "likely manipulated" },
  needs_review: { tone: "--review", word: "uncertain and worth a closer look" },
  likely_real: { tone: "--real", word: "likely authentic" },
  inconclusive: { tone: "--muted", word: "not something these models can assess" },
};
const SUBJECT = { video: "this video", image: "this image", audio: "this recording" };

// ------------------------------------------------------------------ helpers
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false)
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
};
// Never show 0% or 100%: a calibrated model estimate is not certainty.
const pct = (p) => (p == null ? "n/a" : p > 0.99 ? ">99%" : p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const secs = (s) => (s == null ? "" : s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}` : `${s.toFixed(1)} s`);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function scoreColor(p, t) {
  if (p == null) return css("--none");
  if (p >= t.fake) return css("--fake");
  if (p >= t.review) return css("--review");
  return css("--real");
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

function setNav(name) {
  document.querySelectorAll("[data-nav]").forEach((a) =>
    a.dataset.nav === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
}

// ------------------------------------------------------------------ router
let pollTimer = null;
function route() {
  clearTimeout(pollTimer);
  const hash = location.hash || "#/";
  view.replaceChildren();
  let m;
  if ((m = hash.match(/^#\/a\/([0-9a-f]{32})$/))) { setNav(null); showAnalysis(m[1]); }
  else if (hash === "#/history") { setNav("history"); showHistory(); }
  else if (hash === "#/models") { setNav("models"); showModels(); }
  else { setNav("analyze"); showUpload(); }
  view.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------ upload
function showUpload() {
  view.append(document.getElementById("tpl-analyze").content.cloneNode(true));
  const drop = document.getElementById("drop");
  const input = document.getElementById("file");
  input.addEventListener("change", () => input.files[0] && upload(input.files[0]));
  api("/api/health").then((s) => {
    const missing = Object.entries(s.models || {}).filter(([, ok]) => !ok)
      .map(([k]) => (k === "vision_head" ? "face" : "voice"));
    if (missing.length) drop.before(h("p", { class: "notice" },
      `The ${missing.join(" and ")} ${missing.length > 1 ? "models are" : "model is"} not trained on this server yet, so `,
      missing.length > 1 ? "no files can be checked." : missing[0] === "face" ? "images and video faces cannot be checked." : "voices cannot be checked."));
  }).catch(() => {});
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (ev) => { ev.preventDefault(); if (ev.dataTransfer.files[0]) upload(ev.dataTransfer.files[0]); });
}

function setSteps(current, skipped = []) {
  const order = ["upload", "visual", "audio", "fusion"];
  const idx = order.indexOf(current);
  document.querySelectorAll("#steps li").forEach((li) => {
    const i = order.indexOf(li.dataset.step);
    li.className = skipped.includes(li.dataset.step) ? "skip" : i < idx ? "done" : i === idx ? "now" : "";
  });
}

function upload(file) {
  const status = document.getElementById("status");
  const msg = document.getElementById("status-msg");
  const meter = document.getElementById("meter");
  status.hidden = false;
  status.classList.remove("error");
  document.getElementById("status-name").textContent = file.name;
  setSteps("upload");
  msg.textContent = "Uploading";

  const form = new FormData();
  form.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/analyses");
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) meter.style.width = `${(e.loaded / e.total) * 100}%`;
  };
  xhr.onerror = () => fail("The upload did not reach the server. Check that it is running and try again.");
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch { /* keep empty */ }
    if (xhr.status !== 202) return fail(body.detail || `Upload rejected (${xhr.status}).`);
    meter.style.width = "100%";
    const skipped = body.media_kind === "audio" ? ["visual"] : body.media_kind === "image" ? ["audio"] : [];
    msg.textContent = "Uploaded. Waiting for the analysis worker.";
    poll(body.id, skipped);
  };
  xhr.send(form);

  function fail(text) {
    status.classList.add("error");
    msg.textContent = text;
  }

  function poll(id, skipped) {
    api(`/api/analyses/${id}`).then((job) => {
      if (job.state === "done") { location.hash = `#/a/${id}`; return; }
      if (job.state === "failed") return fail(job.error || "The analysis failed.");
      const stage = job.stage && ["visual", "audio", "fusion"].includes(job.stage) ? job.stage : "upload";
      setSteps(stage === "upload" && job.state === "running" ? "visual" : stage, skipped);
      msg.textContent = {
        visual: "Finding faces and scoring sampled frames",
        audio: "Detecting speech and scoring the voice",
        fusion: "Combining the results",
      }[job.stage] || (job.state === "queued" ? "Queued behind another file" : "Decoding the file");
      pollTimer = setTimeout(() => poll(id, skipped), 900);
    }).catch((e) => fail(e.message));
  }
}

// ------------------------------------------------------------------ report
async function showAnalysis(id) {
  let job;
  try { job = await api(`/api/analyses/${id}`); }
  catch (e) { view.append(h("div", { class: "empty" }, h("h2", {}, "This check could not be found"), h("p", {}, e.message), h("p", {}, h("a", { href: "#/" }, "Check another file")))); return; }
  if (job.state !== "done") {
    view.append(h("div", { class: "empty" },
      h("h2", {}, job.state === "failed" ? "This check failed" : "This check is still running"),
      h("p", {}, job.error || "Refresh in a few seconds."), h("p", {}, h("a", { href: "#/" }, "Check another file"))));
    if (job.state !== "failed") pollTimer = setTimeout(route, 1500);
    return;
  }
  renderReport(job.report);
}

function renderReport(r) {
  const t = r.thresholds;
  const v = { ...VERDICT[r.verdict] };
  const subject = r.visual?.status === "analyzed" && r.audio?.status !== "analyzed"
    ? (r.media.kind === "image" ? "The face in this image" : "The face in this video")
    : r.audio?.status === "analyzed" && r.visual?.status !== "analyzed"
      ? (r.media.kind === "audio" ? "The voice in this recording" : "The voice in this video")
      : `${SUBJECT[r.media.kind][0].toUpperCase()}${SUBJECT[r.media.kind].slice(1)}`;
  const failed = [r.visual, r.audio].filter((x) => x && x.status === "failed");
  const headline = r.p_fake == null && failed.length
    ? `This check could not be completed`
    : `${subject} is ${v.word}`;

  view.append(h("div", { class: "report-head" },
    h("span", {}, `${r.filename}, ${r.media.kind}${r.media.duration_s ? `, ${secs(r.media.duration_s)}` : ""}`),
    h("span", { class: "num" }, `Analysed in ${(r.processing_ms / 1000).toFixed(1)} s on ${new Date(r.created_at).toLocaleString()}`),
    h("a", { href: "#/" }, "Check another file")));

  const finding = h("section", { class: "finding", style: `--tone: var(${v.tone})` },
    h("h1", {}, headline),
    r.p_fake == null
      ? h("p", { class: "prob" }, failed.length
          ? failed.map((x) => x.reason).join(" ")
          : r.media.kind === "image" ? "No face was found, so no score was produced."
          : r.media.kind === "audio" ? "Not enough speech was found, so no score was produced."
          : "Neither a face nor enough speech was found, so no score was produced.")
      : h("p", { class: "prob" }, "Estimated probability of manipulation: ", h("strong", { class: "num" }, pct(r.p_fake)),
          r.fusion && r.fusion.method !== "single_modality" ? " after combining face and voice." : "."));
  if (r.p_fake != null) {
    const scale = h("div", { class: "scale", style: `background: linear-gradient(to right, var(--real) 0 ${t.review * 100}%, var(--review) ${t.review * 100}% ${t.fake * 100}%, var(--fake) ${t.fake * 100}% 100%)` },
      h("span", { class: "pin", style: `left: ${r.p_fake * 100}%` }));
    finding.append(scale, h("div", { class: "scale-labels" },
      h("span", {}, "Authentic"), h("span", {}, `Review from ${pct(t.review)}`), h("span", {}, `Manipulated from ${pct(t.fake)}`)));
  }
  const mods = h("div", { class: "modalities" });
  for (const [name, res] of [["Face", r.visual], ["Voice", r.audio]]) {
    if (!res) continue;
    mods.append(h("div", { class: "modality" }, h("h3", {}, name),
      res.status === "analyzed"
        ? h("div", { class: "p num", style: `color: ${scoreColor(res.p_fake, t)}` }, pct(res.p_fake))
        : h("div", { class: "p", style: "color: var(--muted)" }, res.status === "skipped" ? "Not assessed" : "Failed"),
      h("p", { class: "why" }, res.status === "analyzed"
        ? (name === "Face" ? `${res.frames_with_face} of ${res.frames_sampled} sampled frames had a face` : `${secs(res.speech_s)} of speech in ${res.segments.length} windows`)
        : res.reason)));
  }
  if (r.fusion && r.fusion.method !== "single_modality")
    mods.append(h("div", { class: "modality" }, h("h3", {}, "Combined"),
      h("div", { class: "p num", style: `color: ${scoreColor(r.p_fake, t)}` }, pct(r.p_fake)),
      h("p", { class: "why" }, r.fusion.description)));
  finding.append(mods);
  view.append(finding);

  if (r.visual?.status === "analyzed") view.append(renderVisual(r.visual, r.media, t));
  if (r.audio?.status === "analyzed") view.append(renderAudio(r.audio, t));
  view.append(renderMethod(r));
}

function renderVisual(vis, media, t) {
  const sec = h("section", { class: "section" }, h("h2", {}, "Face evidence"));
  if (media.kind === "video") {
    sec.append(h("p", { class: "note" },
      `${vis.frames_sampled} frames were sampled evenly across the video. Each cell below is one frame, coloured by how manipulated the main face looks in it. Hatched cells had no detectable face.`));
    const strip = h("div", { class: "strip", role: "img", "aria-label": "Per-frame manipulation scores" });
    const picked = new Set(vis.evidence.map((e) => e.frame_index));
    for (const f of vis.frames) {
      strip.append(h("button", {
        class: `cell${f.p_fake == null ? " noface" : ""}${picked.has(f.frame_index) ? " picked" : ""}`,
        style: f.p_fake == null ? "" : `background: ${scoreColor(f.p_fake, t)}; opacity: ${0.35 + 0.65 * f.p_fake}`,
        title: `${secs(f.timestamp_s)}: ${f.p_fake == null ? "no face" : pct(f.p_fake)}`,
        type: "button", tabindex: "-1",
      }));
    }
    sec.append(strip, h("div", { class: "axis" }, h("span", {}, "0 s"), h("span", {}, secs(media.duration_s))),
      h("div", { class: "legend" },
        h("span", {}, h("i", { style: `background: var(--real)` }), `below ${pct(t.review)}`),
        h("span", {}, h("i", { style: `background: var(--review)` }), `${pct(t.review)} to ${pct(t.fake)}`),
        h("span", {}, h("i", { style: `background: var(--fake)` }), `${pct(t.fake)} and above`),
        h("span", {}, "Outlined cells are shown below")));
  }
  if (vis.evidence.length) {
    const method = vis.evidence[0].heatmap_method;
    sec.append(h("p", { class: "note" }, media.kind === "video"
      ? "The most suspicious frames of the face that decided the score. Left: the aligned face the model saw. Right: "
      : "Left: the aligned face the model saw. Right: ",
      method === "grad-cam"
        ? "Grad-CAM, the regions that pushed the score towards manipulated. It shows where the model looked, not why."
        : "occlusion sensitivity, how much the score drops when each region is hidden."));
    const grid = h("div", { class: "faces" });
    for (const e of vis.evidence) {
      grid.append(h("figure", { class: "face" }, h("div", { class: "pair" },
        h("img", { src: e.crop_url, alt: `Aligned face at ${secs(e.timestamp_s)}`, loading: "lazy" }),
        e.heatmap_url ? h("img", { src: e.heatmap_url, alt: `Saliency map at ${secs(e.timestamp_s)}`, loading: "lazy" }) : null),
        h("figcaption", {}, media.kind === "video" ? `Frame ${e.frame_index} at ${secs(e.timestamp_s)}, ` : "", "score ",
          h("b", { style: `color: ${scoreColor(e.p_fake, t)}` }, pct(e.p_fake)))));
    }
    sec.append(grid);
  }
  const used = vis.tracks.filter((tr) => tr.used !== false);
  const brief = vis.tracks.filter((tr) => tr.used === false);
  if (used.length > 1) {
    sec.append(h("table", { class: "tracks" },
      h("thead", {}, h("tr", {}, h("th", {}, "Face"), h("th", {}, "Frames"), h("th", {}, "Score"), h("th", {}, "Frame-to-frame spread"))),
      h("tbody", {}, used.map((tr, i) => h("tr", {}, h("td", {}, `Person ${i + 1}`), h("td", { class: "n" }, tr.frames),
        h("td", { class: "n" }, pct(tr.p_fake)), h("td", { class: "n" }, tr.logit_std.toFixed(2)))))));
  }
  if (brief.length && media.kind === "video") {
    const n = brief.reduce((a, tr) => a + tr.frames, 0);
    sec.append(h("p", { class: "note" },
      `Something face-like was also detected briefly (${n} of ${vis.frames_sampled} sampled frames). `,
      "It was too brief to count towards the score and is often a false detection, such as a hand or a face in the background."));
  }
  return sec;
}

function renderAudio(au, t) {
  const sec = h("section", { class: "section" }, h("h2", {}, "Voice evidence"),
    h("p", { class: "note" }, `The recording was split into ${au.segments.length} overlapping 2-second windows of speech. Bars under the spectrogram show the score of each window; the dashed line is the review threshold.`));
  const wrap = h("div", { class: "spectro" });
  if (au.spectrogram_url) wrap.append(h("img", { src: au.spectrogram_url, alt: "Mel spectrogram of the recording, 0 to 8 kHz" }));
  const bars = h("div", { class: "segbars" }, h("div", { class: "line", style: `bottom: ${t.review * 100}%` }));
  const dur = au.duration_s || 1;
  for (const s of au.segments) {
    bars.append(h("div", {
      class: "seg", title: `${secs(s.start_s)} to ${secs(s.end_s)}: ${pct(s.p_fake)}`,
      style: `left: ${(s.start_s / dur) * 100}%; width: ${(Math.min(s.end_s - s.start_s, 2) / dur) * 100}%; height: ${Math.max(3, s.p_fake * 100)}%; background: ${scoreColor(s.p_fake, t)}`,
    }));
  }
  wrap.append(bars);
  sec.append(wrap, h("div", { class: "axis" }, h("span", {}, "0 s"), h("span", {}, secs(au.duration_s))));
  return sec;
}

function renderMethod(r) {
  const sec = h("section", { class: "section method" }, h("h2", {}, "How this was decided"));
  const dl = h("dl");
  for (const [label, res] of [["Face model", r.visual], ["Voice model", r.audio]]) {
    if (!res?.model) continue;
    dl.append(h("dt", {}, label), h("dd", {}, `${res.model.name}: ${res.model.backbone}. Trained on ${res.model.trained_on}.`));
  }
  if (r.fusion) dl.append(h("dt", {}, "Combining"), h("dd", {}, r.fusion.description));
  dl.append(h("dt", {}, "Thresholds"), h("dd", {}, `Needs review from ${pct(r.thresholds.review)}, likely manipulated from ${pct(r.thresholds.fake)}. Scores are calibrated on held-out validation data.`));
  sec.append(dl, h("h3", { style: "margin-top: 2rem" }, "Limits of this result"),
    h("ul", { class: "limits" }, r.limitations.map((l) => h("li", {}, l))),
    h("p", {}, h("a", { href: `/api/analyses/${r.id}`, target: "_blank", rel: "noopener" }, "Raw JSON report")));
  return sec;
}

// ------------------------------------------------------------------ history
async function showHistory() {
  view.append(h("h1", {}, "Past checks"));
  let rows;
  try { rows = await api("/api/analyses"); } catch (e) { view.append(h("p", {}, e.message)); return; }
  if (!rows.length) {
    view.append(h("div", { class: "empty" }, h("p", {}, "Nothing has been checked on this server yet."), h("p", {}, h("a", { href: "#/" }, "Check a file"))));
    return;
  }
  const label = { likely_fake: "Likely manipulated", needs_review: "Needs review", likely_real: "Likely authentic", inconclusive: "Inconclusive" };
  view.append(h("table", { class: "list" },
    h("thead", {}, h("tr", {}, h("th", {}, "File"), h("th", {}, "Type"), h("th", {}, "Result"), h("th", {}, "Score"), h("th", {}, "When"))),
    h("tbody", {}, rows.map((j) => h("tr", {},
      h("td", {}, j.state === "done" ? h("a", { href: `#/a/${j.id}` }, j.filename) : j.filename),
      h("td", {}, j.media_kind),
      h("td", {}, j.state === "done"
        ? h("span", { class: "tag", style: `background: var(${VERDICT[j.verdict].tone})` }, label[j.verdict])
        : j.state === "failed" ? `Failed: ${j.error}` : "Running"),
      h("td", { class: "n" }, j.p_fake == null ? "" : pct(j.p_fake)),
      h("td", { class: "n" }, new Date(j.created_at).toLocaleString()))))));
}

// ------------------------------------------------------------------ models
async function showModels() {
  view.append(h("h1", {}, "How the models perform"),
    h("p", { class: "lede" }, "Every number here comes from data the models never saw during training or tuning. Validation data was used to pick settings and calibrate scores; test data was scored once at the end."));
  let cards;
  try { cards = await api("/api/models"); } catch (e) { view.append(h("p", {}, e.message)); return; }
  const fmt = (x) => (x == null || Number.isNaN(x) ? "n/a" : x.toFixed(3));
  const blocks = [
    ["vision_head", "Face manipulation", { ffpp_test_video_auc: "ROC-AUC, FF++ test videos", ffpp_test_video_accuracy: "Accuracy, FF++ test videos", ffpp_test_video_eer: "Equal error rate, FF++ test" }, "/reports/vision/roc_reliability_confusion.png"],
    ["audio_head", "Synthetic speech", { asvspoof_eval_auc: "ROC-AUC, ASVspoof eval (unseen attacks)", asvspoof_eval_eer: "Equal error rate, ASVspoof eval", in_the_wild_auc: "ROC-AUC, In-the-Wild", in_the_wild_eer: "Equal error rate, In-the-Wild" }, "/reports/audio/roc_reliability.png"],
  ];
  for (const [key, title, labels, fig] of blocks) {
    const c = cards[key];
    if (!c) { view.append(h("section", { class: "model" }, h("h2", {}, title), h("p", {}, "This model has not been trained yet."))); continue; }
    view.append(h("section", { class: "model" }, h("h2", {}, title),
      h("p", { class: "meta" }, `${c.backbone}, ${c.head}.`),
      h("p", {}, `Trained on ${c.trained_on}.`),
      h("div", { class: "metrics" }, Object.entries(labels).filter(([k]) => k in c.headline_metrics).map(([k, l]) =>
        h("div", {}, h("b", {}, fmt(c.headline_metrics[k])), h("span", {}, l)))),
      h("img", { class: "figure", src: fig, alt: `${title} evaluation figures`, loading: "lazy" }),
      h("h3", { style: "margin-top: 1.4rem" }, "Known limits"),
      h("ul", { class: "limits" }, c.limitations.map((l) => h("li", {}, l)))));
  }
  if (cards.fusion) view.append(h("section", { class: "model" }, h("h2", {}, "Combining face and voice"),
    h("p", {}, cards.fusion.rationale || cards.fusion.method)));
}

route();
