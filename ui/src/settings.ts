// The panel with a wallpaper's own settings, as Wallpaper Engine shows them.

import { invoke } from "@tauri-apps/api/core";
import { openUrl } from "@tauri-apps/plugin-opener";
import { holds, type Value } from "./condition";

type Values = Record<string, Value>;

interface Setting {
  name: string;
  type?: string;
  text?: unknown;
  value?: Value;
  condition?: string;
  options?: { label?: unknown; value: Value }[];
  min?: number;
  max?: number;
  step?: number;
  fraction?: boolean;
}

interface Settings {
  published: Setting[];
  chosen: Values;
  // What the user has chosen in Wallpaper Engine itself.
  elsewhere: Values | null;
}

export interface Subject {
  dir: string;
  kind: string;
  // Called when a choice has been saved.
  changed: () => void;
  failed: (error: unknown) => void;
}

const SAVE_AFTER = 150;

// What a label may be made of. The rest of its markup, pictures from the web above all, is left out.
const PLAIN = new Set(["B", "STRONG", "I", "EM", "U", "S", "SMALL", "BIG", "BR", "HR", "P", "DIV", "SPAN", "CENTER", "UL", "OL", "LI", "SUB", "SUP"]);
const HEADINGS = /^H[1-6]$/;
const DROPPED = new Set(["SCRIPT", "STYLE", "TEMPLATE", "TITLE", "IFRAME", "OBJECT", "SVG", "MATH", "NOSCRIPT"]);

function copy(from: Node, to: HTMLElement) {
  for (const node of from.childNodes) {
    if (node.nodeType === Node.TEXT_NODE) {
      to.append(node.textContent ?? "");
      continue;
    }
    if (!(node instanceof Element) || DROPPED.has(node.tagName.toUpperCase())) continue;
    let into = to;
    if (PLAIN.has(node.tagName)) {
      into = document.createElement(node.tagName);
    } else if (HEADINGS.test(node.tagName)) {
      into = document.createElement("div");
      into.className = "label-heading";
    } else if (node.tagName === "FONT") {
      into = document.createElement("span");
      into.style.color = node.getAttribute("color") ?? "";
    } else if (node.tagName === "A" && /^https?:\/\//i.test(node.getAttribute("href") ?? "")) {
      const address = node.getAttribute("href") ?? "";
      const link = document.createElement("button");
      link.className = "link-button";
      link.title = address;
      link.addEventListener("click", () => void openUrl(address));
      into = link;
    }
    copy(node, into);
    if (into !== to) to.append(into);
  }
}

function label(text: unknown, className: string): HTMLElement {
  const node = document.createElement("div");
  node.className = className;
  // Parsing alone runs and fetches nothing.
  copy(new DOMParser().parseFromString(String(text ?? ""), "text/html").body, node);
  return node;
}

function button(text: string, act: () => void, className = "link-button"): HTMLButtonElement {
  const node = document.createElement("button");
  node.className = className;
  node.textContent = text;
  node.addEventListener("click", act);
  return node;
}

function input(type: string): HTMLInputElement {
  const node = document.createElement("input");
  node.type = type;
  return node;
}

// WE writes a colour as "r g b", from 0 to 1.
export function toHex(colour: Value): string {
  const parts = String(colour ?? "").trim().split(/\s+/).map(Number);
  const byte = (part: number | undefined) => Math.round(Math.min(1, Math.max(0, part || 0)) * 255).toString(16).padStart(2, "0");
  return `#${byte(parts[0])}${byte(parts[1])}${byte(parts[2])}`;
}

export function fromHex(hex: string): string {
  return [1, 3, 5].map((at) => String(Number((parseInt(hex.slice(at, at + 2), 16) / 255).toFixed(5)))).join(" ");
}

interface Control {
  node: HTMLElement;
  show: (value: Value) => void;
}

function slider(setting: Setting, choose: (value: Value) => void): Control {
  const node = document.createElement("div");
  node.className = "slider";
  const [range, number] = [input("range"), input("number")];
  const step = setting.step && setting.step > 0 ? setting.step : setting.fraction ? 0.01 : 1;
  for (const control of [range, number]) {
    control.min = String(setting.min ?? 0);
    control.max = String(setting.max ?? 100);
    control.addEventListener("input", () => {
      const value = control.valueAsNumber;
      if (!Number.isFinite(value)) return;
      (control === range ? number : range).value = String(value);
      choose(value);
    });
  }
  range.step = String(step);
  // A published value need not lie on a step, nor within the ends.
  number.step = "any";
  number.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    event.preventDefault();
    const value = (number.valueAsNumber || 0) + (event.key === "ArrowUp" ? step : -step);
    number.value = String(Number(Math.min(Number(number.max), Math.max(Number(number.min), value)).toFixed(6)));
    number.dispatchEvent(new Event("input"));
  });
  node.append(range, number);
  return { node, show: (value) => (range.value = number.value = String(Number(value) || 0)) };
}

function file(setting: Setting, subject: Subject, choose: (value: Value) => void): Control {
  const node = document.createElement("div");
  node.className = "file";
  const name = document.createElement("span");
  const clear = button("Clear", () => choose(""));
  const pick = button(setting.type === "directory" ? "Choose folder…" : "Choose file…", () => {
    invoke<string | null>("pick", { dir: subject.dir, name: setting.name })
      .then((path) => path && choose(path))
      .catch(subject.failed);
  }, "small-button");
  node.append(pick, name, clear);
  return {
    node,
    show: (value) => {
      const path = String(value ?? "");
      name.textContent = path.split(/[\\/]/).pop() || "None chosen";
      name.title = path;
      clear.hidden = !path;
    },
  };
}

function control(setting: Setting, subject: Subject, choose: (value: Value) => void): Control | null {
  switch (setting.type?.toLowerCase()) {
    case "bool": {
      const node = input("checkbox");
      node.addEventListener("change", () => choose(node.checked));
      return { node, show: (value) => (node.checked = Boolean(value)) };
    }
    case "slider":
      return slider(setting, choose);
    case "color": {
      const node = input("color");
      node.addEventListener("input", () => choose(fromHex(node.value)));
      return { node, show: (value) => (node.value = toHex(value)) };
    }
    case "combo": {
      const node = document.createElement("select");
      node.className = "select";
      const options = setting.options ?? [];
      for (const option of options) node.add(new Option(label(option.label, "").textContent || String(option.value)));
      node.addEventListener("change", () => choose(options[node.selectedIndex]?.value));
      return { node, show: (value) => (node.selectedIndex = options.findIndex((option) => String(option.value) === String(value))) };
    }
    case "textinput": {
      const node = input("text");
      node.className = "search";
      node.addEventListener("input", () => choose(node.value));
      return { node, show: (value) => (node.value = String(value ?? "")) };
    }
    case "file":
    case "directory":
    case "scenetexture":
      return file(setting, subject, choose);
    default:
      return null;
  }
}

class Panel {
  readonly node = document.createElement("section");
  private readonly rows: { setting: Setting; row: HTMLElement; reset: HTMLElement; control: Control | null }[] = [];
  private readonly resetAll = button("Reset all", () => this.replace({}));
  private readonly adopt = button("Use my Wallpaper Engine settings", () => this.replace({ ...this.data.elsewhere }));
  private timer = 0;

  constructor(private readonly data: Settings, private readonly subject: Subject) {
    this.node.className = "options settings";
    const head = document.createElement("div");
    head.className = "settings-head";
    const title = document.createElement("h3");
    title.textContent = "Settings";
    head.append(title, this.resetAll);
    this.node.append(head, this.adopt);
    for (const setting of data.published) this.add(setting);
    this.update();
  }

  get empty(): boolean {
    return this.rows.length === 0;
  }

  private add(setting: Setting) {
    // WE tints its own window with it, and hands it to scenes and pages; a video has no use for it.
    if (setting.name === "schemecolor" && this.subject.kind === "video") return;
    const made = control(setting, this.subject, (value) => this.choose(setting, value));
    const row = document.createElement("div");
    const kind = setting.type?.toLowerCase() ?? "text";
    row.className = `setting ${kind}`;
    const reset = button("↺", () => this.choose(setting, setting.value), "reset");
    reset.title = "Back to the wallpaper's own";
    const text = label(setting.text ?? (made ? setting.name : ""), kind === "group" ? "setting-group" : "setting-label");
    if (!made) {
      if (!text.textContent?.trim() && !text.querySelector("hr")) return;
      row.append(text);
    } else {
      row.append(text, reset, made.node);
      const named = made.node.matches("input, select") ? made.node : made.node.querySelector("input, button");
      named?.setAttribute("aria-label", text.textContent?.trim() || setting.name);
      if (setting.name === "schemecolor") row.append(label("Few wallpapers show it anywhere.", "field-hint"));
    }
    this.rows.push({ setting, row, reset, control: made });
    this.node.append(row);
    made?.show(this.value(setting));
  }

  private value(setting: Setting): Value {
    return setting.name in this.data.chosen ? this.data.chosen[setting.name] : setting.value;
  }

  private choose(setting: Setting, value: Value) {
    if (value === undefined) value = "";
    if (value === (setting.value ?? "")) delete this.data.chosen[setting.name];
    else this.data.chosen[setting.name] = value;
    // The one in hand is left alone, or a number could not be typed.
    const row = this.rows.find((row) => row.setting === setting);
    if (!row?.control?.node.contains(document.activeElement) || row.control.node.classList.contains("file")) row?.control?.show(value);
    this.save();
  }

  private replace(values: Values) {
    this.data.chosen = values;
    for (const { setting, control } of this.rows) control?.show(this.value(setting));
    this.save();
  }

  private update() {
    const values = new Map(this.data.published.map((setting) => [setting.name, this.value(setting)]));
    for (const { setting, row, reset } of this.rows) {
      row.hidden = !holds(setting.condition, values);
      reset.classList.toggle("unneeded", !(setting.name in this.data.chosen));
    }
    const { chosen, elsewhere } = this.data;
    this.resetAll.hidden = Object.keys(chosen).length === 0;
    const same = elsewhere && Object.keys({ ...elsewhere, ...chosen }).every((name) => elsewhere[name] === chosen[name]);
    this.adopt.hidden = !elsewhere || Boolean(same);
  }

  private save() {
    this.update();
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => {
      invoke("save_settings", { dir: this.subject.dir, values: this.data.chosen }).then(this.subject.changed, this.subject.failed);
    }, SAVE_AFTER);
  }
}

// A place for the settings, filled once they are read and left empty when there are none.
export function renderSettings(subject: Subject): HTMLElement {
  const place = document.createElement("div");
  place.className = "settings-place";
  invoke<Settings>("settings", { dir: subject.dir, language: navigator.language })
    .then((data) => {
      const panel = new Panel(data, subject);
      if (!panel.empty) place.append(panel.node);
    })
    .catch(subject.failed);
  return place;
}
