// The page that `anybatch serve` shows at /playground.
//
// It knows nothing about particular models. The form is built from the same
// OpenAPI document that /docs uses, and results are drawn by their shape, so
// models written by users get a page too.
//
//   form.js      controls for the parameters
//   result.js    pictures, bars, text
//   snippets.js  the request as a curl command and as a Python program
//
// Everything from the server or the user is inserted as text, never as HTML.

import { ParamSet, listDepth, sample, simplify } from "./form.js";
import { asText, buildView, findRegions, isObject, make, renderPng, view, zoomBy } from "./result.js";
import { curlSnippet, pythonSnippet } from "./snippets.js";

const RERUN_DELAY_MS = 250;
const KEY_STORAGE = "anybatch-api-key";
const SIDES = ["A", "B"];
// In a link, the parameters of side B; no parameter can have a dot in its name.
const B_PREFIX = "B.";

const $ = (id) => document.getElementById(id);

const state = {
  path: "", // of the inference endpoint, relative to the page
  task: "",
  takesFiles: false,
  takesText: false, // otherwise the input is typed as JSON
  needsKey: false,
  listDepth: 0, // nested lists in one input
  schemas: {}, // of the parameters
  required: [],
  sets: [], // one ParamSet, or two while comparing
  side: 0, // the set shown in the form
  files: [], // [{file, url}]
  selected: 0, // which input is shown
  tab: "view",
  results: [], // [{params, answer, call}], one for each set
  shown: [], // the files that `results` are about
  request: null, // AbortController of the run in progress
  timer: 0,
};

// ------------------------------------------------------------ the form

/** Read the OpenAPI document and build the form. */
async function start() {
  const response = await fetch("openapi.json");
  if (!response.ok) throw new Error(`The server answered ${response.status}.`);
  const api = await response.json();
  const definitions = api.components?.schemas ?? {};
  // The inference endpoint is the one that takes files in the field "file".
  const [path, item] = Object.entries(api.paths).find(
    ([, { post }]) => post?.requestBody?.content?.["multipart/form-data"]?.schema?.properties?.file,
  );
  const body = item.post.requestBody.content["application/json"].schema;
  // background would turn the answer into a job, and regions into several
  // results for one image; the page can show neither.
  const { model, input, background, regions, ...params } = body.properties;
  const oneInput = simplify(input.anyOf[0], definitions);

  state.path = path.replace(/^\//, "");
  state.task = path.split("/").pop();
  state.needsKey = Boolean(item.post.security);
  state.takesFiles = oneInput.format === "byte";
  state.takesText = oneInput.type === "string";
  state.listDepth = listDepth(oneInput, definitions);
  state.schemas = Object.fromEntries(
    Object.entries(params).map(([name, schema]) => [name, simplify(schema, definitions)]),
  );
  state.required = body.required;
  document.title = `${model.example} · anybatch`;
  $("model").textContent = model.example;
  $("endpoint").textContent = `POST ${path}`;

  $("key-field").hidden = !state.needsKey;
  if (state.needsKey) $("key").value = sessionStorage.getItem(KEY_STORAGE) ?? "";
  $("drop").hidden = !state.takesFiles;
  $("value-field").hidden = state.takesFiles;
  if (!state.takesFiles && !state.takesText) {
    $("value-title").textContent = "Input, as JSON";
    $("value-hint").textContent = "One input, or a list of several.";
    $("value").value = JSON.stringify(sample(oneInput, definitions));
  }
  const hasParams = Object.keys(params).length > 0;
  $("params").hidden = $("link").hidden = !hasParams;
  readLink();
  showStatus(state.takesFiles ? "Choose a file to see what the model returns." : "Enter an input and press Run.");
  await showExamples();
}

/** Use one set of parameters, or two to compare; their values are given. */
function useSets(values) {
  state.sets = values.map((items) => {
    const set = new ParamSet(state.schemas, state.required);
    set.write(items);
    return set;
  });
  const isComparing = values.length > 1;
  $("fields").replaceChildren(...state.sets.map(({ element }) => element));
  $("sides").hidden = !isComparing;
  $("compare").textContent = isComparing ? "Stop comparing" : "Compare";
  $("compare").setAttribute("aria-pressed", String(isComparing));
  showSide(isComparing ? 1 : 0);
}

/** Show the controls of one side. */
function showSide(side) {
  state.side = side;
  state.sets.forEach(({ element }, position) => (element.hidden = position !== side));
  [...$("sides").children].forEach((button, position) =>
    button.setAttribute("aria-pressed", String(position === side)),
  );
}

/** Offer the examples of the server, if it has any. */
async function showExamples() {
  const response = await fetch("playground/examples");
  if (!response.ok) return;
  const names = (await response.json()).data;
  const buttons = names.map((name) => {
    const url = `playground/examples/${encodeURIComponent(name)}`;
    const button = make("button", { type: "button", title: name });
    const text = () => button.replaceChildren(name.replace(/\.(txt|json)$/i, ""));
    if (state.takesFiles && /\.(jpe?g|png|webp|gif|bmp)$/i.test(name)) {
      const image = make("img", { src: url, alt: name, loading: "lazy" });
      image.addEventListener("error", () => {
        button.classList.remove("image");
        text();
      });
      button.className = "image";
      button.append(image);
    } else {
      text();
    }
    button.addEventListener("click", () => void useExample(name, url));
    return button;
  });
  $("example-list").replaceChildren(...buttons);
  $("examples").hidden = names.length === 0;
}

/** Put an example into the form and run it. */
async function useExample(name, url) {
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`The example ${name} is gone.`);
    if (state.takesFiles) {
      const content = await response.blob();
      useFiles([new File([content], name, { type: content.type })]);
    } else {
      $("value").value = (await response.text()).trimEnd();
      state.selected = 0;
      await run();
    }
  } catch (error) {
    showStatus(explain(error), true);
  }
}

// ------------------------------------------------------------ the link

/** Keep the parameters in the address, so that it can be reloaded or shared. */
function updateLink() {
  const values = new URLSearchParams();
  state.sets.forEach((set, side) => {
    for (const [name, value] of Object.entries(set.read())) values.append(`${side ? B_PREFIX : ""}${name}`, asText(value));
  });
  // Without it, a comparison with the defaults would not be one after a reload.
  if (state.sets.length > 1) values.append(B_PREFIX, "");
  // The part after # never reaches a server. The input and the key are not in it.
  const hash = values.toString();
  history.replaceState(null, "", hash ? `#${hash}` : location.pathname + location.search);
}

/** Set the parameters from the address. */
function readLink() {
  const sides = [{}, {}];
  let isComparing = false;
  for (const [name, value] of new URLSearchParams(location.hash.slice(1))) {
    const isB = name.startsWith(B_PREFIX);
    isComparing ||= isB;
    sides[Number(isB)][isB ? name.slice(B_PREFIX.length) : name] = value;
  }
  useSets(isComparing ? sides : sides.slice(0, 1));
}

/** Copy text and say so in the element with the name of the button. */
async function copy(text, label) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Browsers have no clipboard API on http://, except for localhost.
    const area = make("textarea", { value: text });
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  // The name is kept aside: a second click would find "Copied" instead of it.
  label.dataset.name ??= label.textContent;
  label.textContent = "Copied";
  setTimeout(() => (label.textContent = label.dataset.name), 1200);
}

// --------------------------------------------------------- the request

/** Show a line above the result; empty text hides it. */
function showStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

/** Say what went wrong; fetch reports a dead server as a TypeError. */
const explain = (error) =>
  error instanceof TypeError ? "The server cannot be reached. Is it still running?" : error.message;

/** Read the typed input; throws if it is not JSON although it has to be. */
function readValue() {
  const text = $("value").value;
  if (state.takesText) return text;
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new Error(`The input is not valid JSON: ${error.message}`);
  }
}

/** Tell whether a typed value holds several inputs, as the server would. */
function isSeveral(value) {
  let depth = 0;
  let inner = value;
  for (; Array.isArray(inner); inner = inner[0]) depth += 1;
  return depth > (isObject(inner) ? 0 : state.listDepth);
}

/** Send one request. */
async function send(params, signal) {
  const headers = {};
  if (state.needsKey) headers.Authorization = `Bearer ${$("key").value.trim()}`;
  const url = new URL(".", document.baseURI).href.replace(/\/$/, "");
  const call = { url, task: state.task, needsKey: state.needsKey, params };
  let body;
  if (state.takesFiles) {
    body = new FormData();
    for (const { file } of state.files) body.append("file", file);
    for (const [name, value] of Object.entries(params)) body.append(name, asText(value));
    call.files = state.files.map(({ file }) => file.name);
    call.isMany = call.files.length > 1;
  } else {
    call.value = readValue();
    call.isMany = isSeveral(call.value);
    body = JSON.stringify({ input: call.value, ...params });
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(state.path, { method: "POST", body, headers, signal });
  const answer = await response.json().catch(() => null);
  if (!response.ok) throw new Error(answer?.error?.message ?? `The server answered ${response.status}.`);
  if (answer === null) throw new Error("The answer is not JSON.");
  return { params, answer, call };
}

/** Send the form and show the answer; a newer run replaces an older one. */
async function run() {
  clearTimeout(state.timer);
  if (state.takesFiles && state.files.length === 0) {
    showStatus("Choose a file first.", true);
    return;
  }
  const wrong = state.sets.findIndex((set) => !set.isValid());
  if (wrong !== -1) {
    // Marks the wrong field; a request would only be answered with 400.
    showSide(wrong);
    $("form").reportValidity();
    return;
  }
  state.request?.abort();
  const request = new AbortController();
  state.request = request;
  const files = state.files;
  const isFirst = state.results.length === 0;
  $("result").classList.add("stale");
  // Later runs only dim the old result: a line that comes and goes would make
  // the page jump while a slider moves.
  if (isFirst) showStatus("Running…");
  let side = 0;
  try {
    const params = state.sets.map((set) => set.read());
    const results = [];
    // One after the other: together they would share a batch, and their times
    // could not be compared.
    for (; side < params.length; side++) results.push(await send(params[side], request.signal));
    if (state.needsKey) sessionStorage.setItem(KEY_STORAGE, $("key").value.trim());
    state.results = results;
    state.shown = files;
    showStatus("");
    render();
    $("result").hidden = false;
    $("result").classList.remove("stale");
  } catch (error) {
    if (request.signal.aborted) return; // a newer run took over
    showStatus(`${state.sets.length > 1 ? `${SIDES[side]}: ` : ""}${explain(error)}`, true);
  }
}

/** Run again shortly after a change, once there is something to run on. */
function rerunSoon() {
  clearTimeout(state.timer);
  updateLink();
  if (!$("auto").checked || state.results.length === 0) return;
  // A half-typed number must not open the browser's error bubble.
  if (state.sets.every((set) => set.isValid())) state.timer = setTimeout(run, RERUN_DELAY_MS);
}

/** Replace the chosen files and run on them. */
function useFiles(files) {
  if (files.length === 0) return;
  // The old previews may still be on the screen until the answer arrives.
  const old = state.files;
  state.files = files.map((file) => ({ file, url: URL.createObjectURL(file) }));
  state.selected = 0;
  zoomBy(0); // a position in the old image means nothing in the new one
  showZoom();
  void run().finally(() => {
    for (const entry of old) if (!state.shown.includes(entry)) URL.revokeObjectURL(entry.url);
  });
}

// ---------------------------------------------------------- the result

/** Give what the model returned for the selected input. */
function outputOf({ answer }) {
  const { index, object, ...output } = answer.data[state.selected];
  return output;
}

/** Show the selected input of the last results. */
function render() {
  const { data } = state.results[0].answer;
  state.selected = Math.min(state.selected, data.length - 1);
  $("thumbs").replaceChildren(...(data.length > 1 ? data.map((_, position) => buildThumb(position)) : []));
  const regions = state.results.flatMap((result) => findRegions(outputOf(result)));
  const hasPicture = state.shown[state.selected]?.file.type.startsWith("image/") ?? false;
  $("tools").hidden = !hasPicture || state.tab !== "view" || regions.length === 0;
  $("opacity-field").hidden = !regions.some(({ item }) => item.mask);
  $("columns").classList.toggle("two", state.results.length > 1);
  $("columns").replaceChildren(...state.results.map(buildColumn));
  applyStyle();
}

/** Lay out the result of one side. */
function buildColumn(result, side) {
  const column = make("article", { className: "column" });
  const output = outputOf(result);
  const entry = state.shown[state.selected];
  if (state.results.length > 1) {
    const changed = Object.entries(result.params).map(([name, value]) => `${name}=${asText(value)}`);
    column.append(make("h2", {}, `${SIDES[side]} `, make("small", {}, changed.join(" ") || "defaults")));
  }
  if (state.tab === "view") {
    const content = buildView(output, entry, render);
    const details = content.querySelector(".details");
    details.append(buildTimings(result, side));
    if (entry?.file.type.startsWith("image/") && findRegions(output).length > 0) {
      const button = make("button", { type: "button", className: "quiet" }, "Download image");
      button.addEventListener("click", () => void download(entry, output, side));
      details.append(button);
    }
    column.append(content);
    return column;
  }
  const text = {
    json: () => JSON.stringify(result.answer, null, 2),
    curl: () => curlSnippet(result.call),
    python: () => pythonSnippet({ ...result.call, output }),
  }[state.tab]();
  const button = make("button", { type: "button" }, "Copy");
  button.addEventListener("click", () => void copy(text, button));
  column.append(make("div", { className: "code" }, make("pre", { tabIndex: 0 }, text), button));
  if (state.tab === "python") {
    const install = "https://github.com/vasilypht/anybatch/tree/main/client";
    column.append(make("p", {}, "It needs ", make("a", { href: install, rel: "noreferrer" }, "anybatch-client"), "."));
  }
  return column;
}

/** Show where the time went, and for side B how much longer it took than A. */
function buildTimings({ answer: { timings } }, side) {
  const names = { total_ms: "Total", decode_ms: "Decoding", queue_ms: "Queue", infer_ms: "Model" };
  const list = make("dl", { className: "timings" });
  for (const [name, title] of Object.entries(names)) {
    if (timings[name] === undefined) continue;
    const value = make("dd", {}, `${timings[name].toFixed(1)} ms`);
    if (side > 0 && name === "total_ms") {
      const change = timings[name] - state.results[0].answer.timings[name];
      value.append(` (${change < 0 ? "−" : "+"}${Math.abs(change).toFixed(1)})`);
    }
    list.append(make("div", {}, make("dt", {}, title), value));
  }
  return list;
}

/** Build the button that selects one of several inputs. */
function buildThumb(position) {
  const entry = state.shown[position];
  const isImage = entry?.file.type.startsWith("image/");
  const name = entry?.file.name ?? `Input ${position + 1}`;
  const button = make("button", { type: "button", title: name });
  button.append(isImage ? make("img", { src: entry.url, alt: name }) : String(position + 1));
  button.setAttribute("aria-pressed", String(position === state.selected));
  button.addEventListener("click", () => {
    state.selected = position;
    render();
    $("thumbs").children[position].focus();
  });
  return button;
}

/** Save the image with everything drawn on it. */
async function download(entry, output, side) {
  const suffix = state.results.length > 1 ? `-${SIDES[side]}` : "";
  const url = URL.createObjectURL(await renderPng(entry, output));
  make("a", { href: url, download: `${entry.file.name.replace(/\.\w+$/, "")}-result${suffix}.png` }).click();
  // The browser reads the content after click() has returned.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** Apply the switches above the picture that need no new drawing. */
function applyStyle() {
  $("columns").classList.toggle("no-labels", !view.labels);
  $("columns").style.setProperty("--mask-opacity", String(view.opacity));
}

const showZoom = () => ($("zoom-reset").textContent = `${Math.round(view.zoom * 100)}%`);

// ---------------------------------------------------------- the events

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  void run();
});
$("fields").addEventListener("input", rerunSoon);
$("value").addEventListener("input", rerunSoon);
$("reset").addEventListener("click", () => {
  state.sets[state.side].write({});
  rerunSoon();
});
$("compare").addEventListener("click", () => {
  const values = state.sets[0].read();
  useSets(state.sets.length > 1 ? [values] : [values, values]);
  rerunSoon();
});
$("sides").addEventListener("click", (event) => {
  const side = [...$("sides").children].indexOf(event.target);
  if (side !== -1) showSide(side);
});
$("link").addEventListener("click", () => {
  updateLink();
  void copy(location.href, $("link").querySelector("span"));
});
// Fires for a link pasted into this tab, but not for updateLink().
window.addEventListener("hashchange", () => {
  readLink();
  rerunSoon();
});
$("files").addEventListener("change", (event) => {
  useFiles([...event.target.files]);
  event.target.value = ""; // choosing the same file again is a change, too
});
document.addEventListener("paste", (event) => {
  if (state.takesFiles && event.clipboardData.files.length > 0) useFiles([...event.clipboardData.files]);
});
// On the whole page: a file dropped beside the target would replace the page.
document.addEventListener("dragover", (event) => {
  event.preventDefault();
  $("drop").classList.add("over");
});
document.addEventListener("dragleave", (event) => {
  if (event.relatedTarget === null) $("drop").classList.remove("over");
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop").classList.remove("over");
  if (state.takesFiles) useFiles([...event.dataTransfer.files]);
});
$("tabs").addEventListener("click", (event) => {
  const chosen = event.target.closest("[role=tab]");
  if (chosen === null) return;
  state.tab = chosen.dataset.tab;
  for (const tab of $("tabs").children) tab.setAttribute("aria-selected", String(tab === chosen));
  render();
});
$("labels").addEventListener("change", (event) => {
  view.labels = event.target.checked;
  applyStyle();
});
$("opacity").addEventListener("input", (event) => {
  view.opacity = event.target.value / 100;
  applyStyle();
});
for (const [id, factor] of [["zoom-in", 1.5], ["zoom-out", 1 / 1.5], ["zoom-reset", 0]]) {
  $(id).addEventListener("click", () => {
    zoomBy(factor);
    showZoom();
  });
}
$("columns").addEventListener("zoom", showZoom);

start().catch((error) => showStatus(`The description of the model did not load. ${error.message}`, true));
