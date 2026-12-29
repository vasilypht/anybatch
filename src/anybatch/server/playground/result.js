// The results: pictures with boxes and masks, bars, text.
//
// Results are drawn by their shape: a `box` or a `polygon` goes on the image,
// `top` becomes bars, `text` is text, `segments` are parts of a recording, and anything else is shown as JSON.
// Everything from the server is inserted as text, never as HTML.

// Dark enough for the white text of the tags.
const COLORS = ["#1f4ed8", "#c2410c", "#0f7a55", "#a21caf", "#b4232f", "#0e7490", "#6d3fd1", "#8a6100"];
const MAX_ZOOM = 16;

/** How to draw; shared by all pictures, so that two of them can be compared. */
export const view = {
  labels: true,
  opacity: 0.35, // of masks
  hidden: new Set(), // classes
  zoom: 1, // 1 fits the image into the page
  scroll: [0, 0], // of a picture that is zoomed in
  colors: new Map(), // by class; kept, so that a class never changes its color
};

/** Create an element; string children become text nodes. */
export function make(tag, properties = {}, ...children) {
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

export const isObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);
export const asText = (value) => (typeof value === "string" ? value : JSON.stringify(value));
const isPoint = (value) => Array.isArray(value) && value.length === 2 && value.every(Number.isFinite);
const formatScore = (score) => (typeof score === "number" ? score.toFixed(2) : "");
const tagText = ({ label, score }) => `${asText(label)} ${formatScore(score)}`.trim();

/** Find everything that has a place on the image, in any list of the output. */
export function findRegions(output) {
  const items = Object.values(output)
    .filter(Array.isArray)
    .flat()
    .filter((item) => isObject(item) && outlineOf(item) !== null);
  return items.map((item) => {
    const kind = item.label === undefined ? "" : asText(item.label);
    if (!view.colors.has(kind)) view.colors.set(kind, COLORS[view.colors.size % COLORS.length]);
    return { item, kind, outline: outlineOf(item), color: view.colors.get(kind) };
  });
}

/** Give the corners of an item, or null if it has no place on the image. */
function outlineOf({ box, polygon }) {
  if (Array.isArray(polygon) && polygon.length > 2 && polygon.every(isPoint)) return polygon;
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return null;
  const [x1, y1, x2, y2] = box;
  return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
}

/** Lay out one result; `redraw` is called when a class is hidden or shown. */
export function buildView(output, entry, redraw) {
  const all = findRegions(output);
  const regions = all.filter(({ kind }) => !view.hidden.has(kind));
  const details = make("div", { className: "details" });
  const parts = [details];
  // Elements to highlight together: a region and its row in the list.
  const pairs = regions.map(() => []);

  if (entry?.file.type.startsWith("image/")) parts.unshift(buildPicture(entry, output, regions, pairs));
  else if (entry) details.append(make("p", {}, entry.file.name));
  // Only a recording has segments; a browser may take the type of its file for a video.
  const segments = Array.isArray(output.segments) ? output.segments.filter((item) => Number.isFinite(item?.start)) : [];
  const player = entry && segments.length > 0 ? make("audio", { src: entry.url, controls: true, preload: "metadata" }) : null;
  if (player) details.append(player);

  if (Array.isArray(output.top)) {
    details.append(make("p", { className: "big" }, asText(output.label ?? "")), buildBars(output.top));
  } else if (typeof output.text === "string") {
    details.append(make("p", { className: "text" }, output.text || "No text found."));
    if (segments.length > 0) details.append(buildSegments(segments, player));
  } else if (Array.isArray(output.embedding)) {
    const start = output.embedding.slice(0, 8).map((value) => value?.toFixed?.(4) ?? asText(value));
    details.append(make("p", { className: "big" }, `${output.embedding.length} numbers`));
    details.append(make("p", {}, `They start with ${start.join(", ")}`));
  } else if (all.length === 0) {
    const isEmpty = Array.isArray(output.detections) && output.detections.length === 0;
    if (isEmpty) details.append(make("p", {}, "Nothing found."));
    else if ("output" in output && !isObject(output.output) && !Array.isArray(output.output))
      details.append(make("p", { className: "big" }, asText(output.output)));
    else details.append(make("pre", {}, JSON.stringify("output" in output ? output.output : output, null, 2)));
  }
  if (all.length > 0) {
    const rows = regions.map(({ item, color }, position) => {
      const name = asText(item.label ?? item.text ?? `#${position + 1}`);
      const row = make("li", {}, make("i"), make("span", {}, name), make("b", {}, formatScore(item.score)));
      row.style.setProperty("--c", color);
      pairs[position].push(row);
      return row;
    });
    const count = regions.length === all.length ? `${all.length} found` : `${all.length} found, ${regions.length} shown`;
    details.append(make("p", { className: "count" }, count), buildKinds(all, redraw), make("ul", { className: "rows" }, ...rows));
  }
  for (const elements of pairs) linkHover(elements);
  return make("div", { className: "view" }, ...parts);
}

/** List the parts of a recording; a click on one plays it from there. */
function buildSegments(segments, player) {
  const rows = segments.map(({ start, text }) => {
    const row = make("button", { type: "button", title: "Play from here" }, make("b", {}, formatTime(start)), make("span", {}, asText(text)));
    row.disabled = player === null;
    row.addEventListener("click", () => {
      player.currentTime = start;
      void player.play().catch(() => {}); // The player itself shows that it cannot read the file.
    });
    return row;
  });
  return make("div", { className: "segments" }, ...rows);
}

/** Write seconds as minutes and seconds: 75.3 is "1:15.3". */
function formatTime(seconds) {
  const tenths = Math.round(seconds * 10);
  return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
}

/** Highlight elements together; `elements` may still grow. */
function linkHover(elements, targets = elements) {
  const toggle = (isActive) => elements.forEach((element) => element.classList.toggle("active", isActive));
  for (const element of targets) {
    element.addEventListener("pointerenter", () => toggle(true));
    element.addEventListener("pointerleave", () => toggle(false));
  }
}

/** Build the buttons that hide classes; nothing for a single class. */
function buildKinds(regions, redraw) {
  const counts = new Map();
  for (const { kind, color } of regions) counts.set(kind, { color, count: (counts.get(kind)?.count ?? 0) + 1 });
  const kinds = make("div", { className: "kinds" });
  if (counts.size < 2) {
    // A class hidden before must not stay hidden without a way back.
    if (![...counts.keys()].some((kind) => view.hidden.has(kind))) return kinds;
  }
  for (const [kind, { color, count }] of counts) {
    const button = make("button", { type: "button", title: "Show or hide" }, make("i"), `${kind || "no class"} ${count}`);
    button.style.setProperty("--c", color);
    button.setAttribute("aria-pressed", String(!view.hidden.has(kind)));
    button.addEventListener("click", () => {
      if (!view.hidden.delete(kind)) view.hidden.add(kind);
      redraw();
    });
    kinds.append(button);
  }
  return kinds;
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

// ------------------------------------------------------------- the picture

/** Draw the regions over the image, in a frame that scrolls when zoomed in. */
function buildPicture(entry, output, regions, pairs) {
  const picture = make("div", { className: "picture" });
  const stage = make("div", { className: "stage" }, picture);
  const image = make("img", { src: entry.url, alt: entry.file.name, draggable: false });
  picture.append(image);
  image.addEventListener("error", () => {
    // TIFF, for example: the model reads it, but most browsers do not.
    picture.replaceChildren(make("p", {}, "This browser cannot show the format of the image."));
  });
  image.addEventListener("load", () => {
    const { width, height } = sizeOf(image, output);
    // In a narrow column the frame takes the shape of the image.
    stage.style.setProperty("--ratio", String(width / height));
    // An SVG with the size of the image scales together with it.
    const drawing = makeSvg("svg", { viewBox: `0 0 ${width} ${height}`, preserveAspectRatio: "none" });
    const tags = [];
    regions.forEach(({ item, outline, color }, position) => {
      const group = makeSvg("g");
      group.style.setProperty("--c", color);
      if (item.mask?.format === "polygon") group.append(makeSvg("path", { class: "mask", d: pathOf(item.mask.points) }));
      group.append(makeSvg("path", { class: "region", d: pathOf([outline]) }));
      drawing.append(group);
      pairs[position].push(group);
      linkHover(pairs[position], [group]);
      // Recognized text is in the list; over the image it would hide the image.
      if (item.label !== undefined) {
        const tag = make("span", { className: "tag" }, tagText(item));
        tag.style.setProperty("--c", color);
        tags.push({ tag, outline });
      }
    });
    const masks = drawRunLengths(regions);
    if (masks !== null) picture.append(masks);
    picture.append(drawing, ...tags.map(({ tag }) => tag));
    zoomStage(stage);
    // Tags keep their size while the picture changes its own, with the zoom or
    // the window, so their places are found again. The first call is immediate.
    new ResizeObserver(() => {
      const scale = picture.clientWidth / width;
      const sizes = tags.map(({ tag, outline }) => ({ outline, width: tag.offsetWidth, height: tag.offsetHeight }));
      placeTags(sizes, scale, picture.clientWidth, picture.clientHeight).forEach(([x, y], position) => {
        tags[position].tag.style.left = `${x}px`;
        tags[position].tag.style.top = `${y}px`;
      });
    }).observe(picture);
  });
  addPanning(stage);
  return stage;
}

/**
 * Give the size that the coordinates refer to: that of the upright image,
 * which is also what the browser reports.
 */
function sizeOf(image, output) {
  return { width: output.width ?? image.naturalWidth, height: output.height ?? image.naturalHeight };
}

/** Write closed outlines as the path of an SVG. */
const pathOf = (outlines) =>
  outlines.map((points) => `M${points.map((point) => point.join(" ")).join("L")}Z`).join("");

/**
 * Find places for tags: inside the image, and not over each other.
 *
 * Each tag has its `width`, `height`, and the `outline` it belongs to, whose
 * coordinates are multiplied by `scale`. Earlier tags choose first. A tag for
 * which everything around its outline is taken covers another one.
 */
function placeTags(tags, scale, width, height) {
  const placed = [];
  return tags.map((tag) => {
    const xs = tag.outline.map(([x]) => x * scale);
    const ys = tag.outline.map(([, y]) => y * scale);
    const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const inside = ([x, y]) => [
      Math.max(0, Math.min(x, width - tag.width)),
      Math.max(0, Math.min(y, height - tag.height)),
    ];
    const covers = ([x, y], [otherX, otherY, other]) =>
      x < otherX + other.width && otherX < x + tag.width && y < otherY + other.height && otherY < y + tag.height;
    const isFree = (place) => !placed.some((other) => covers(place, other));
    // Just right of the tags in the way, while that is still at the outline.
    const besides = placed
      .filter((other) => covers(inside([left, top]), other))
      .map(([x, , other]) => [x + other.width + 1, top])
      .filter(([x]) => x < right);
    // The usual place first, then others that still touch the outline.
    const places = [
      [left, top],
      ...besides,
      [left, top - tag.height],
      [right - tag.width, top],
      [right - tag.width, top - tag.height],
      [left, bottom - tag.height],
      [left, bottom],
      [right - tag.width, bottom - tag.height],
      [right - tag.width, bottom],
    ].map(inside);
    const place = places.find(isFree) ?? places[0];
    placed.push([...place, tag]);
    return place;
  });
}

/** Paint COCO run-length masks, which go down the columns; null if there are none. */
function drawRunLengths(regions) {
  const masks = regions.filter(({ item }) => item.mask?.format === "rle");
  if (masks.length === 0) return null;
  const [height, width] = masks[0].item.mask.size;
  const canvas = make("canvas", { width, height });
  const context = canvas.getContext("2d");
  const pixels = context.createImageData(width, height);
  const colors = new Uint32Array(pixels.data.buffer);
  for (const { item, color } of masks) {
    const channels = [1, 3, 5].map((start) => parseInt(color.slice(start, start + 2), 16));
    // Opaque: the page and the download apply the opacity.
    const packed = new Uint32Array(new Uint8ClampedArray([...channels, 255]).buffer)[0];
    let position = 0;
    item.mask.counts.forEach((count, run) => {
      const end = position + count;
      // Runs of background and object alternate, starting with background.
      if (run % 2 === 0) position = end;
      for (; position < end; position++) colors[(position % height) * width + Math.floor(position / height)] = packed;
    });
  }
  context.putImageData(pixels, 0, 0);
  return canvas;
}

/** Draw the image with its regions in full size, as a PNG file. */
export async function renderPng(entry, output) {
  const image = make("img", { src: entry.url });
  await image.decode();
  const { width, height } = sizeOf(image, output);
  const canvas = make("canvas", { width, height });
  const context = canvas.getContext("2d");
  context.drawImage(image, 0, 0, width, height);
  const regions = findRegions(output).filter(({ kind }) => !view.hidden.has(kind));
  // On the page the lines have a fixed width; here they follow the image.
  const unit = Math.max(1, Math.max(width, height) / 800);
  context.globalAlpha = view.opacity;
  const masks = drawRunLengths(regions);
  if (masks !== null) context.drawImage(masks, 0, 0, width, height);
  for (const { item, color } of regions) {
    context.fillStyle = color;
    if (item.mask?.format === "polygon") context.fill(new Path2D(pathOf(item.mask.points)), "evenodd");
  }
  context.globalAlpha = 1;
  context.lineWidth = 2.5 * unit;
  for (const { outline, color } of regions) {
    context.strokeStyle = color;
    context.stroke(new Path2D(pathOf([outline])));
  }
  context.font = `${13 * unit}px system-ui, sans-serif`;
  context.textBaseline = "middle";
  const tags = regions
    .filter(({ item }) => view.labels && item.label !== undefined)
    .map(({ item, outline, color }) => {
      const text = tagText(item);
      return { text, outline, color, width: context.measureText(text).width + 10 * unit, height: 20 * unit };
    });
  placeTags(tags, 1, width, height).forEach(([x, y], position) => {
    const tag = tags[position];
    context.fillStyle = tag.color;
    context.fillRect(x, y, tag.width, tag.height);
    context.fillStyle = "#ffffff";
    context.fillText(tag.text, x + 5 * unit, y + tag.height / 2);
  });
  return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
}

// ---------------------------------------------------------------- the zoom

/** Apply the zoom and the position to one picture. */
function zoomStage(stage) {
  const image = stage.querySelector("img");
  if (image === null) return;
  // The width that fits the page depends on the layout, so it is measured.
  stage.classList.remove("zoomed");
  image.style.width = "";
  if (view.zoom === 1) return;
  const { clientWidth } = image;
  image.style.width = `${clientWidth * view.zoom}px`;
  stage.classList.add("zoomed");
  stage.scrollTo(...view.scroll);
}

/** Zoom all pictures by a factor around a point, given in shares of the frame. */
export function zoomBy(factor, [x, y] = [0.5, 0.5]) {
  const zoom = Math.min(MAX_ZOOM, Math.max(1, view.zoom * factor));
  const stages = [...document.querySelectorAll(".stage")];
  const ratio = zoom / view.zoom;
  view.zoom = zoom;
  const image = stages[0]?.querySelector("img");
  if (!image) return;
  const { clientWidth, clientHeight } = stages[0];
  const { offsetWidth, offsetHeight } = image;
  // The point stays where it is, and everything else moves away from it. An
  // image smaller than its frame is centered, so it starts at an offset.
  const move = (scroll, point, frame, size) => {
    const offset = (length) => Math.max(0, (frame - length) / 2);
    return (scroll + point - offset(size)) * ratio + offset(size * ratio) - point;
  };
  const [left, top] = view.scroll;
  view.scroll = [move(left, x * clientWidth, clientWidth, offsetWidth), move(top, y * clientHeight, clientHeight, offsetHeight)];
  for (const stage of stages) zoomStage(stage);
  // The browser has limited the position to what exists.
  view.scroll = [stages[0].scrollLeft, stages[0].scrollTop];
}

/** Let a picture be moved by dragging and zoomed by a pinch or Ctrl and the wheel. */
function addPanning(stage) {
  stage.addEventListener("scroll", () => {
    if (view.zoom === 1) return;
    view.scroll = [stage.scrollLeft, stage.scrollTop];
    // Setting the position it already has fires no event, so this ends.
    for (const other of document.querySelectorAll(".stage")) if (other !== stage) other.scrollTo(...view.scroll);
  });
  stage.addEventListener("pointerdown", (event) => {
    // Touch screens scroll by themselves.
    if (view.zoom === 1 || event.pointerType !== "mouse" || event.button !== 0) return;
    stage.setPointerCapture(event.pointerId);
    const move = ({ movementX, movementY }) => stage.scrollBy(-movementX, -movementY);
    stage.addEventListener("pointermove", move);
    stage.addEventListener("lostpointercapture", () => stage.removeEventListener("pointermove", move), { once: true });
  });
  stage.addEventListener(
    "wheel",
    (event) => {
      if (!event.ctrlKey) return; // a pinch on a touchpad arrives as Ctrl and the wheel
      event.preventDefault();
      const frame = stage.getBoundingClientRect();
      const point = [(event.clientX - frame.left) / frame.width, (event.clientY - frame.top) / frame.height];
      zoomBy(Math.exp(-event.deltaY / 200), point);
      stage.dispatchEvent(new CustomEvent("zoom", { bubbles: true }));
    },
    { passive: false },
  );
}
