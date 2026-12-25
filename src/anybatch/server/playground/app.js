// The page that `anybatch serve` shows at /playground.
//
// It knows nothing about particular models. The form is built from the same
// OpenAPI document that /docs uses, and results are drawn by their shape: a
// `box` or a `polygon` goes on the image, `top` becomes bars, `text` is text,
// and anything else is shown as JSON. Models written by users get a page too.
//
// Everything from the server or the user is inserted as text, never as HTML.

const RERUN_DELAY_MS = 250;
const KEY_STORAGE = "anybatch-api-key";
// Dark enough for the white text of the tags.
const COLORS = ["#1f4ed8", "#c2410c", "#0f7a55", "#a21caf", "#b4232f", "#0e7490", "#6d3fd1", "#8a6100"];

const $ = (id) => document.getElementById(id);

const state = {
  path: "", // of the inference endpoint, relative to the page
  modelName: "",
  takesFiles: false,
  takesText: false, // otherwise the input is typed as JSON
  needsKey: false,
  params: [], // [{name, read, reset}], in the order of the form
  files: [], // [{file, url}]
  selected: 0, // which input is shown
  answer: null, // last successful response
  shown: [], // the files that `answer` is about
  request: null, // AbortController of the request in flight
  timer: 0,
};

/** Create an element; string children become text nodes. */
function make(tag, properties = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
}

/** Create an SVG element with attributes. */
function makeSvg(tag, attributes = {}, ...children) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

const isObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);
const isPoint = (value) => Array.isArray(value) && value.length === 2 && value.every(Number.isFinite);
const formatScore = (score) => (typeof score === "number" ? score.toFixed(2) : "");
const asText = (value) => (typeof value === "string" ? value : JSON.stringify(value));

// ---------------------------------------------------------------- the form

/** Follow `$ref` and drop the `null` of an optional parameter. */
function simplify(schema, definitions) {
  if (schema.$ref) {
    const { $ref, ...rest } = schema;
    return simplify({ ...definitions[$ref.split("/").pop()], ...rest }, definitions);
  }
  const variants = schema.anyOf?.filter((variant) => variant.type !== "null");
  if (variants?.length === 1) {
    const { anyOf, ...rest } = schema;
    return simplify({ ...variants[0], ...rest }, definitions);
  }
  return schema;
}

/** Read what was typed for a list, an object, or a union: JSON, or else plain text. */
function parseLoose(text, schema) {
  const isBareList = schema.type === "array" && !text.startsWith("[");
  if (isBareList && schema.items?.type === "string") return text.split(",").map((item) => item.trim());
  // "0, 2" is a natural way to write a list of numbers.
  const json = isBareList ? `[${text}]` : text;
  try {
    return JSON.parse(json);
  } catch {
    return text; // the server explains what it expected
  }
}

/**
 * Build the control of one parameter.
 *
 * `read` returns undefined for a value that is empty or the default, and such
 * a parameter is not sent: the server owns the defaults.
 */
function buildParam(name, schema, required) {
  const initial = schema.default ?? null;
  const field = make("label", { className: "field" }, make("span", {}, name));
  let control;
  let value;
  const minimum = schema.minimum ?? schema.exclusiveMinimum;
  const maximum = schema.maximum ?? schema.exclusiveMaximum;
  const isNumber = schema.type === "number" || schema.type === "integer";

  if (schema.enum) {
    // Options are found by position, because a value may be a number.
    const choices = initial === null ? [null, ...schema.enum] : schema.enum;
    control = make("select", {}, ...choices.map((choice) => make("option", {}, choice === null ? "" : String(choice))));
    value = () => choices[control.selectedIndex];
    field.append(control);
  } else if (schema.type === "boolean" && initial !== null) {
    control = make("input", { type: "checkbox" });
    value = () => control.checked;
    field.append(control);
  } else {
    control = make("input", { type: isNumber ? "number" : "text", autocomplete: "off" });
    if (isNumber) {
      control.step = schema.type === "integer" ? "1" : "any";
      if (minimum !== undefined) control.min = minimum;
      if (maximum !== undefined) control.max = maximum;
      value = () => (control.value === "" ? null : Number(control.value));
    } else if (schema.type === "string") {
      value = () => (control.value === "" ? null : control.value);
    } else {
      control.placeholder = schema.type !== "array" ? "JSON" : schema.items?.type === "string" ? "a, b" : "0, 2";
      value = () => (control.value.trim() === "" ? null : parseLoose(control.value.trim(), schema));
    }
    control.required = required;
    if (isNumber && initial !== null && minimum !== undefined && maximum !== undefined) {
      const slider = make("input", { type: "range", min: minimum, max: maximum });
      slider.step = schema.type === "integer" ? "1" : String((maximum - minimum) / 100);
      slider.setAttribute("aria-label", name);
      slider.addEventListener("input", () => (control.value = slider.value));
      control.addEventListener("input", () => (slider.value = control.value));
      control.slider = slider;
      field.append(make("div", { className: "slider" }, slider, control));
    } else {
      field.append(control);
    }
  }
  if (schema.description) field.append(make("small", {}, schema.description));

  const reset = () => {
    if (control.type === "checkbox") control.checked = initial;
    else if (schema.enum) control.selectedIndex = initial === null ? 0 : schema.enum.indexOf(initial);
    else control.value = initial === null ? "" : asText(initial);
    if (control.slider) control.slider.value = control.value;
  };
  reset();
  const read = () => {
    const current = value();
    return current === null || (!required && JSON.stringify(current) === JSON.stringify(initial)) ? undefined : current;
  };
  return { field, param: { name, read, reset } };
}

/** Invent an input of the right shape, for the user to edit. */
function sample(schema, definitions, depth = 0) {
  const plain = simplify(schema, definitions);
  const variant = plain.anyOf?.[0] ?? plain.oneOf?.[0];
  if (plain.examples?.length) return plain.examples[0];
  if (plain.default !== undefined) return plain.default;
  if (plain.enum) return plain.enum[0];
  if (depth > 5) return null; // a type that contains itself
  if (variant) return sample(variant, definitions, depth + 1);
  if (plain.type === "array") return [sample(plain.items ?? {}, definitions, depth + 1)];
  if (plain.type === "object") {
    // A table row with column names of the user's own.
    if (!plain.properties && isObject(plain.additionalProperties)) {
      return { name: sample(plain.additionalProperties, definitions, depth + 1) };
    }
    const entries = Object.entries(plain.properties ?? {});
    return Object.fromEntries(entries.map(([name, item]) => [name, sample(item, definitions, depth + 1)]));
  }
  return { string: "text", boolean: false, null: null }[plain.type] ?? 0;
}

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
  // background would turn the answer into a job, which the page cannot show.
  const { model, input, background, ...params } = body.properties;
  const oneInput = simplify(input.anyOf[0], definitions);

  state.path = path.replace(/^\//, "");
  state.modelName = model.example;
  state.needsKey = Boolean(item.post.security);
  state.takesFiles = oneInput.format === "byte";
  state.takesText = oneInput.type === "string";
  document.title = `${state.modelName} · anybatch`;
  $("model").textContent = state.modelName;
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
  for (const [name, schema] of Object.entries(params)) {
    const { field, param } = buildParam(name, simplify(schema, definitions), body.required.includes(name));
    $("fields").append(field);
    state.params.push(param);
  }
  $("params").hidden = state.params.length === 0;
  showStatus(state.takesFiles ? "Choose a file to see what the model returns." : "Enter an input and press Run.");
}

// ------------------------------------------------------------- the request

/** Show a line above the result; empty text hides it. */
function showStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

/** Collect the parameters that differ from the defaults. */
function readParams() {
  const values = state.params.map(({ name, read }) => [name, read()]);
  return Object.fromEntries(values.filter(([, value]) => value !== undefined));
}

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

/** Send the form and show the answer; a newer request replaces an older one. */
async function run() {
  clearTimeout(state.timer);
  if (state.takesFiles && state.files.length === 0) {
    showStatus("Choose a file first.", true);
    return;
  }
  // Marks the wrong field; a request would only be answered with 400.
  if (!$("form").reportValidity()) return;
  state.request?.abort();
  const request = new AbortController();
  state.request = request;
  const files = state.files;
  const headers = {};
  if (state.needsKey) headers.Authorization = `Bearer ${$("key").value.trim()}`;
  $("result").classList.add("stale");
  // Later runs only dim the old result: a line that comes and goes would make
  // the page jump while a slider moves.
  if (state.answer === null) showStatus("Running…");
  try {
    const params = readParams();
    let body;
    let command;
    if (state.takesFiles) {
      body = new FormData();
      for (const { file } of files) body.append("file", file);
      for (const [name, value] of Object.entries(params)) body.append(name, asText(value));
      command = curlCommand(files.map(({ file }) => `-F ${quote(`file=@"${file.name}"`)}`).concat(
        Object.entries(params).map(([name, value]) => `--form-string ${quote(`${name}=${asText(value)}`)}`),
      ));
    } else {
      body = JSON.stringify({ input: readValue(), ...params });
      headers["Content-Type"] = "application/json";
      command = curlCommand([`-H ${quote("Content-Type: application/json")}`, `-d ${quote(body)}`]);
    }
    const response = await fetch(state.path, { method: "POST", body, headers, signal: request.signal });
    const answer = await response.json().catch(() => null);
    if (!response.ok) throw new Error(answer?.error?.message ?? `The server answered ${response.status}.`);
    if (answer === null) throw new Error("The answer is not JSON.");
    if (state.needsKey) sessionStorage.setItem(KEY_STORAGE, $("key").value.trim());
    state.answer = answer;
    state.shown = files;
    $("curl").textContent = command;
    showStatus("");
    render();
    $("result").hidden = false;
    $("result").classList.remove("stale");
  } catch (error) {
    if (request.signal.aborted) return; // a newer request took over
    const unreachable = error instanceof TypeError;
    showStatus(unreachable ? "The server cannot be reached. Is it still running?" : error.message, true);
  }
}

/** Run again shortly after a change, once there is something to run on. */
function rerunSoon() {
  clearTimeout(state.timer);
  if (!$("auto").checked || state.answer === null) return;
  // A half-typed number must not open the browser's error bubble.
  if ($("form").checkValidity()) state.timer = setTimeout(run, RERUN_DELAY_MS);
}

/** Quote an argument for a POSIX shell. */
const quote = (text) => `'${text.replaceAll("'", `'\\''`)}'`;

/** Write the request as a command; the key itself is never shown. */
function curlCommand(options) {
  const lines = [`curl ${quote(new URL(state.path, document.baseURI).href)}`];
  if (state.needsKey) lines.push('-H "Authorization: Bearer $ANYBATCH_API_KEY"');
  return [...lines, ...options].join(" \\\n  ");
}

/** Replace the chosen files and run on them. */
function useFiles(files) {
  if (files.length === 0) return;
  // The old previews may still be on the screen until the answer arrives.
  const old = state.files;
  state.files = files.map((file) => ({ file, url: URL.createObjectURL(file) }));
  state.selected = 0;
  void run().finally(() => {
    for (const entry of old) if (!state.shown.includes(entry)) URL.revokeObjectURL(entry.url);
  });
}

// -------------------------------------------------------------- the result

/** Show the selected input of the last answer. */
function render() {
  const { data, timings } = state.answer;
  state.selected = Math.min(state.selected, data.length - 1);
  const { index, object, ...output } = data[state.selected];

  const names = { total_ms: "Total", decode_ms: "Decoding", queue_ms: "Queue", infer_ms: "Model" };
  const shown = Object.entries(names).filter(([name]) => timings[name] !== undefined);
  $("timings").replaceChildren(
    ...shown.map(([name, title]) =>
      make("div", {}, make("dt", {}, title), make("dd", {}, `${timings[name].toFixed(1)} ms`)),
    ),
  );
  $("thumbs").replaceChildren(...(data.length > 1 ? data.map((_, position) => buildThumb(position)) : []));
  $("json").textContent = JSON.stringify(state.answer, null, 2);
  $("view").replaceChildren(...buildView(output, state.shown[state.selected]));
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

/** Find everything that has a place on the image, in any list of the output. */
function findRegions(output) {
  const lists = Object.values(output).filter(Array.isArray);
  const items = lists.flat().filter((item) => isObject(item) && (outlineOf(item) !== null));
  const colors = new Map(); // one color per class, in order of appearance
  return items.map((item) => {
    const kind = item.label ?? "";
    if (!colors.has(kind)) colors.set(kind, COLORS[colors.size % COLORS.length]);
    return { item, outline: outlineOf(item), color: colors.get(kind) };
  });
}

/** Give the corners of an item, or null if it has no place on the image. */
function outlineOf({ box, polygon }) {
  if (Array.isArray(polygon) && polygon.length > 2 && polygon.every(isPoint)) return polygon;
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return null;
  const [x1, y1, x2, y2] = box;
  return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
}

/** Lay out one result. */
function buildView(output, entry) {
  const regions = findRegions(output);
  const details = make("div", { className: "details" });
  const parts = [details];
  // Elements to highlight together: a region and its row in the list.
  const pairs = regions.map(() => []);

  if (entry?.file.type.startsWith("image/")) parts.unshift(buildPicture(entry, output, regions, pairs));
  else if (entry) details.append(make("p", {}, entry.file.name));

  if (Array.isArray(output.top)) {
    details.append(make("p", { className: "big" }, asText(output.label ?? "")), buildBars(output.top));
  } else if (typeof output.text === "string") {
    details.append(make("p", { className: "text" }, output.text || "No text found."));
  } else if (regions.length === 0) {
    const isEmpty = Array.isArray(output.detections) && output.detections.length === 0;
    if (isEmpty) details.append(make("p", {}, "Nothing found."));
    else if ("output" in output && !isObject(output.output) && !Array.isArray(output.output))
      details.append(make("p", { className: "big" }, asText(output.output)));
    else details.append(make("pre", {}, JSON.stringify("output" in output ? output.output : output, null, 2)));
  }
  if (regions.length > 0) {
    const rows = regions.map(({ item, color }, position) => {
      const name = asText(item.label ?? item.text ?? `#${position + 1}`);
      const row = make("li", {}, make("i"), make("span", {}, name), make("b", {}, formatScore(item.score)));
      row.style.setProperty("--c", color);
      pairs[position].push(row);
      return row;
    });
    details.append(make("p", {}, `${regions.length} found`), make("ul", { className: "rows" }, ...rows));
  }
  for (const elements of pairs) {
    const toggle = (isActive) => elements.forEach((element) => element.classList.toggle("active", isActive));
    for (const element of elements) {
      element.addEventListener("pointerenter", () => toggle(true));
      element.addEventListener("pointerleave", () => toggle(false));
    }
  }
  return parts;
}

/** Show classes as bars; a model without probabilities gets a plain list. */
function buildBars(top) {
  const rows = top.map(({ label, score }) => {
    const row = make("div", {}, make("span", {}, asText(label)), make("b", {}, formatScore(score)));
    if (typeof score === "number") row.append(make("meter", { min: 0, max: 1, value: score }));
    return row;
  });
  return make("div", { className: "bars" }, ...rows);
}

/** Draw the regions over the image. */
function buildPicture(entry, output, regions, pairs) {
  const picture = make("div", { className: "picture" });
  const image = make("img", { src: entry.url, alt: entry.file.name });
  picture.append(image);
  image.addEventListener("error", () => {
    // TIFF, for example: the model reads it, but most browsers do not.
    picture.replaceChildren(make("p", {}, "This browser cannot show the format of the image."));
  });
  image.addEventListener("load", () => {
    // Coordinates are pixels of the upright image, which is also what the
    // browser reports. An SVG with that size scales together with the image.
    const width = output.width ?? image.naturalWidth;
    const height = output.height ?? image.naturalHeight;
    const drawing = makeSvg("svg", { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none" });
    const tags = [];
    const runLengths = [];
    regions.forEach(({ item, outline, color }, position) => {
      const group = makeSvg("g");
      group.style.setProperty("--c", color);
      if (item.mask?.format === "polygon") {
        const shape = item.mask.points.map((points) => `M${points.map((point) => point.join(" ")).join("L")}Z`);
        group.append(makeSvg("path", { class: "mask", d: shape.join("") }));
      } else if (item.mask?.format === "rle") {
        runLengths.push({ mask: item.mask, color });
      }
      group.append(makeSvg("polygon", { class: "region", points: outline.map((point) => point.join(",")).join(" ") }));
      drawing.append(group);
      pairs[position].push(group);
      group.addEventListener("pointerenter", () => pairs[position].forEach((part) => part.classList.add("active")));
      group.addEventListener("pointerleave", () => pairs[position].forEach((part) => part.classList.remove("active")));
      // Recognized text is in the list; over the image it would hide the image.
      if (item.label !== undefined) {
        const tag = make("span", { className: "tag" }, `${asText(item.label)} ${formatScore(item.score)}`);
        tag.style.setProperty("--c", color);
        tag.style.left = `${(Math.max(0, Math.min(...outline.map(([x]) => x))) / width) * 100}%`;
        tag.style.top = `${(Math.max(0, Math.min(...outline.map(([, y]) => y))) / height) * 100}%`;
        tags.push(tag);
      }
    });
    if (runLengths.length > 0) picture.append(drawRunLengths(runLengths));
    picture.append(drawing, ...tags);
  });
  return picture;
}

/** Paint COCO run-length masks, which go down the columns, onto a canvas. */
function drawRunLengths(masks) {
  const [height, width] = masks[0].mask.size;
  const canvas = make("canvas", { width, height });
  const context = canvas.getContext("2d");
  const pixels = context.createImageData(width, height);
  const colors = new Uint32Array(pixels.data.buffer);
  for (const { mask, color } of masks) {
    const [red, green, blue] = [1, 3, 5].map((start) => parseInt(color.slice(start, start + 2), 16));
    const packed = new Uint32Array(new Uint8ClampedArray([red, green, blue, 115]).buffer)[0];
    let position = 0;
    mask.counts.forEach((count, run) => {
      const end = position + count;
      // Runs of background and object alternate, starting with background.
      if (run % 2 === 0) position = end;
      for (; position < end; position++) colors[(position % height) * width + Math.floor(position / height)] = packed;
    });
  }
  context.putImageData(pixels, 0, 0);
  return canvas;
}

// -------------------------------------------------------------- the events

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  void run();
});
$("fields").addEventListener("input", rerunSoon);
$("value").addEventListener("input", rerunSoon);
$("reset").addEventListener("click", () => {
  for (const { reset } of state.params) reset();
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
  for (const tab of $("tabs").children) {
    tab.setAttribute("aria-selected", String(tab === chosen));
    $(tab.getAttribute("aria-controls")).hidden = tab !== chosen;
  }
});

start().catch((error) => showStatus(`The description of the model did not load. ${error.message}`, true));
