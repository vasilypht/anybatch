// The request of the page, written as a command and as a program.
//
// Both can be pasted and run. The API key is never in them: they read it from
// the variable ANYBATCH_API_KEY.

import { asText } from "./result.js";

const KEYWORDS = new Set(
  (
    "False None True and as assert async await break class continue def del elif else except finally for from global if " +
    "import in is lambda nonlocal not or pass raise return try while with yield"
  ).split(" "),
);
// The methods of anybatch-client, with what a result needs to fit each, and a
// line that shows it. A model of one's own may use the task but not the shape.
const METHODS = {
  detect: [(output) => "width" in output && Array.isArray(output.detections), printDetections],
  segment: [(output) => output.detections?.every((item) => item.mask) ?? false, printDetections],
  ocr: [(output) => output.lines?.every((line) => line.polygon) ?? false, (name) => `print(${name}.text)`],
  transcribe: [(output) => Array.isArray(output.segments), (name) => `print(${name}.text)`],
  classify: [(output) => Array.isArray(output.top), (name) => `print(${name}.label, ${name}.score)`],
  embeddings: [(output) => Array.isArray(output.embedding), (name) => `print(len(${name}.embedding))`],
  predict: [(output) => "output" in output, (name) => `print(${name}.output)`],
};
const FILE_TASKS = ["detect", "segment", "ocr", "transcribe"];

function printDetections(name) {
  return `for item in ${name}.detections:\n    print(item.label, item.score, item.box)`;
}

/** Quote an argument for a POSIX shell. */
const quote = (text) => `'${text.replaceAll("'", `'\\''`)}'`;

/**
 * Write the request as a curl command.
 *
 * `call` has the `url`, `task`, and `needsKey` of the server, the `params`,
 * and either `files`, names of files, or `value`, the input itself.
 */
export function curlSnippet({ url, task, needsKey, params, files, value }) {
  const lines = [`curl ${quote(`${url}/v1/${task}`)}`];
  if (needsKey) lines.push('-H "Authorization: Bearer $ANYBATCH_API_KEY"');
  if (files) {
    // curl reads \" and \\ inside the quoted name of a file.
    const names = files.map((name) => name.replaceAll("\\", "\\\\").replaceAll('"', '\\"'));
    lines.push(...names.map((name) => `-F ${quote(`file=@"${name}"`)}`));
    lines.push(...Object.entries(params).map(([name, item]) => `--form-string ${quote(`${name}=${asText(item)}`)}`));
  } else {
    lines.push(`-H ${quote("Content-Type: application/json")}`);
    // --data-raw: text that starts with @ is not the name of a file.
    lines.push(`--data-raw ${quote(JSON.stringify({ input: value, ...params }))}`);
  }
  return lines.join(" \\\n  ");
}

/** Write a JSON value as a Python literal. */
function literal(value) {
  if (value === null) return "None";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (Array.isArray(value)) return `[${value.map(literal).join(", ")}]`;
  if (typeof value === "object") {
    return `{${Object.entries(value).map(([name, item]) => `${literal(name)}: ${literal(item)}`).join(", ")}}`;
  }
  return JSON.stringify(value); // numbers, and strings, whose escapes Python shares
}

/** Write parameters as keyword arguments. */
function keywords(params) {
  const isPlain = (name) => /^[A-Za-z_]\w*$/.test(name) && !KEYWORDS.has(name) && name !== "result_type";
  const names = Object.keys(params);
  if (names.length > 0 && !names.every(isPlain)) return [`**${literal(params)}`];
  return names.map((name) => `${name}=${literal(params[name])}`);
}

/**
 * Write the request as a program that uses anybatch-client.
 *
 * Takes what `curlSnippet` takes, and also `isMany`, whether there are several
 * inputs, and `output`, a result, which tells whether the method named after
 * the task fits this model.
 */
export function pythonSnippet({ url, task, needsKey, params, files, value, isMany, output }) {
  const takesPaths = FILE_TASKS.includes(task);
  const [fits, print] = METHODS[task] ?? [() => false];
  const isKnown = fits(output) && (!takesPaths || files !== undefined);
  // Outside of the methods for files, a string is text and not a path.
  const file = (name) => (isKnown && takesPaths ? literal(name) : `Path(${literal(name)})`);
  const inputs = files === undefined ? literal(value) : isMany ? `[${files.map(file).join(", ")}]` : file(files[0]);

  const method = `${isKnown ? task : "infer"}${isMany ? "_many" : ""}`;
  const options = [...(isKnown ? [] : [literal(task)]), inputs, ...keywords(params)].join(", ");
  const show = isKnown ? print("result") : "print(result)";
  const lines = isMany
    ? [`for result in client.${method}(${options}):`, ...indent(show)]
    : [`result = client.${method}(${options})`, ...show.split("\n")];

  const imports = [
    ...(needsKey ? ["import os"] : []),
    ...(files !== undefined && !(isKnown && takesPaths) ? ["from pathlib import Path"] : []),
  ];
  const key = needsKey ? ', api_key=os.environ["ANYBATCH_API_KEY"]' : "";
  return [
    ...imports,
    ...(imports.length > 0 ? [""] : []),
    "from anybatch_client import Client",
    "",
    `with Client(${literal(url)}${key}) as client:`,
    ...indent(lines.join("\n")),
  ].join("\n");
}

const indent = (text) => text.split("\n").map((line) => `    ${line}`);
