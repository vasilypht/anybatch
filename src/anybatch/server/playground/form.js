// The form: controls for the parameters of a model, built from its JSON schema.

import { asText, isObject, make } from "./result.js";

/** Follow `$ref` and drop the `null` of an optional parameter. */
export function simplify(schema, definitions) {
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
 * a parameter is not sent: the server owns the defaults. `write` takes a value
 * as text, and undefined for the default.
 */
function buildParam(name, schema, required) {
  const initial = schema.default ?? null;
  const field = make("label", { className: "field" }, make("span", {}, name));
  let control;
  let value;
  let show = (text) => (control.value = text ?? "");
  const minimum = schema.minimum ?? schema.exclusiveMinimum;
  const maximum = schema.maximum ?? schema.exclusiveMaximum;
  const isNumber = schema.type === "number" || schema.type === "integer";

  if (schema.enum) {
    // Options are found by position, because a value may be a number.
    const choices = initial === null ? [null, ...schema.enum] : schema.enum;
    control = make("select", {}, ...choices.map((choice) => make("option", {}, choice === null ? "" : String(choice))));
    value = () => choices[control.selectedIndex];
    show = (text) => (control.selectedIndex = Math.max(0, choices.findIndex((choice) => String(choice) === text)));
    field.append(control);
  } else if (schema.type === "boolean" && initial !== null) {
    control = make("input", { type: "checkbox" });
    value = () => control.checked;
    show = (text) => (control.checked = text === "true");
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
      show = (text) => (slider.value = control.value = text ?? "");
      field.append(make("div", { className: "slider" }, slider, control));
    } else {
      field.append(control);
    }
  }
  if (schema.description) {
    // Shown over the field while the pointer is on the name, or always on a
    // touch screen. Inside the label, so screen readers read it in any case.
    field.classList.add("described");
    field.append(make("small", {}, schema.description));
  }

  const write = (text) => show(text ?? (initial === null ? undefined : asText(initial)));
  write();
  const read = () => {
    const current = value();
    return current === null || (!required && JSON.stringify(current) === JSON.stringify(initial)) ? undefined : current;
  };
  return { name, field, read, write };
}

/** The controls of all parameters. A comparison has two such sets. */
export class ParamSet {
  constructor(schemas, required) {
    this.params = Object.entries(schemas).map(([name, schema]) => buildParam(name, schema, required.includes(name)));
    this.element = make("div", { className: "fields" }, ...this.params.map(({ field }) => field));
  }

  /** Collect the parameters that differ from the defaults. */
  read() {
    const values = this.params.map(({ name, read }) => [name, read()]);
    return Object.fromEntries(values.filter(([, value]) => value !== undefined));
  }

  /** Set every parameter; the ones that are not given get their default. */
  write(values) {
    for (const { name, write } of this.params) write(Object.hasOwn(values, name) ? asText(values[name]) : undefined);
  }

  /** Tell whether the browser accepts what was typed. */
  isValid() {
    return [...this.element.querySelectorAll("input")].every((control) => control.validity.valid);
  }
}

/** Invent an input of the right shape, for the user to edit. */
export function sample(schema, definitions, depth = 0) {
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

/** Count the nested lists at the start of one input: 1 for a table row, 0 for a text. */
export function listDepth(schema, definitions, depth = 0) {
  const plain = simplify(schema, definitions);
  if (depth > 5) return 0;
  if (plain.anyOf) return Math.max(...plain.anyOf.map((variant) => listDepth(variant, definitions, depth + 1)));
  return plain.type === "array" ? 1 + listDepth(plain.items ?? {}, definitions, depth + 1) : 0;
}
