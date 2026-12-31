import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { openUrl, revealItemInDir } from "@tauri-apps/plugin-opener";
import { renderSettings } from "./settings";

type Source = "workshop" | "default" | "mine";

interface Wallpaper {
  id: string;
  dir: string;
  source: Source;
  title: string;
  kind: string;
  preview: string | null;
  tags: string[];
  rating: string | null;
  description: string | null;
  added: number;
  foreign: boolean;
  blocked: string | null;
}

interface Install {
  steam: string | null;
  app: string | null;
  assets: { path: string; origin: "env" | "install" } | null;
  folders: { path: string; source: Source }[];
  notes: string[];
}

interface Library {
  install: Install;
  engine: { path: string; origin: "env" | "bundled" | "repo" | "path" } | null;
  wallpapers: Wallpaper[];
  running: string | null;
  // The wallpaper on the desktop, and whether there can be one here.
  wallpaper: string | null;
  desktop: boolean;
}

interface Settings {
  fps: string;
  scale: string;
  volume: string;
  weAssets: boolean;
  pauseFor: string;
  allAccounts: boolean;
}

const SOURCE_LABEL: Record<Source, string> = { workshop: "Workshop", default: "Bundled with WE", mine: "My projects" };
const KIND_LABEL: Record<string, string> = { scene: "Scene", video: "Video", web: "Web", application: "App" };
const LOG_LIMIT = 1000;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const state = {
  library: null as Library | null,
  selected: null as string | null,
  running: null as string | null,
  // What is on the desktop, or about to be.
  wallpaper: null as string | null,
  log: [] as string[],
  // The wallpaper whose output that is.
  logOf: null as string | null,
  kind: "",
  query: "",
  playableOnly: false,
  sort: "added",
  settings: loadSettings(),
};

function loadSettings(): Settings {
  const fallback = { fps: "", scale: "", volume: "", weAssets: true, pauseFor: "maximized", allAccounts: false };
  try {
    return { ...fallback, ...JSON.parse(localStorage.getItem("simulate-settings") ?? "{}") };
  } catch {
    return fallback;
  }
}

function saveSettings() {
  try {
    localStorage.setItem("simulate-settings", JSON.stringify(state.settings));
  } catch {
    // A settings write that fails only costs remembering them.
  }
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function byDir(dir: string | null): Wallpaper | undefined {
  return state.library?.wallpapers.find((wallpaper) => wallpaper.dir === dir);
}

// What the account filter leaves, which is what the "Installed" count counts.
function accountWallpapers(): Wallpaper[] {
  return (state.library?.wallpapers ?? []).filter((wallpaper) => state.settings.allAccounts || !wallpaper.foreign);
}

function visibleWallpapers(): Wallpaper[] {
  const query = state.query.trim().toLowerCase();
  const list = accountWallpapers().filter((wallpaper) => {
    if (state.kind && wallpaper.kind !== state.kind) return false;
    if (state.playableOnly && wallpaper.blocked) return false;
    if (!query) return true;
    return (
      wallpaper.title.toLowerCase().includes(query) ||
      wallpaper.id.includes(query) ||
      wallpaper.tags.some((tag) => tag.toLowerCase().includes(query))
    );
  });
  if (state.sort === "title") list.sort((a, b) => a.title.localeCompare(b.title));
  return list;
}

// Animated previews stay on their first frame until hovered: a grid of a hundred playing GIFs is a CPU load of its own.
const previewObserver = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      previewObserver.unobserve(entry.target);
      loadThumbnail(entry.target as HTMLElement);
    }
  },
  { rootMargin: "400px" },
);

function loadThumbnail(frame: HTMLElement) {
  const src = frame.dataset.src;
  if (!src) return;
  const image = new Image();
  image.decoding = "async";
  image.onload = () => {
    if (!frame.dataset.animated) {
      image.className = "thumb";
      frame.prepend(image);
      return;
    }
    const canvas = element("canvas", "thumb");
    const ratio = window.devicePixelRatio || 1;
    const box = frame.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(box.width * ratio));
    canvas.height = Math.max(1, Math.round(box.height * ratio));
    const context = canvas.getContext("2d");
    if (context) {
      // object-fit: cover, by hand.
      const scale = Math.max(canvas.width / image.naturalWidth, canvas.height / image.naturalHeight);
      const width = image.naturalWidth * scale;
      const height = image.naturalHeight * scale;
      context.drawImage(image, (canvas.width - width) / 2, (canvas.height - height) / 2, width, height);
    }
    frame.prepend(canvas);
  };
  image.src = src;
}

function renderGrid() {
  const grid = $("grid");
  const list = visibleWallpapers();
  $("count").textContent = state.library ? String(accountWallpapers().length) : "";
  // Nothing to choose on a computer with one account.
  $("accounts").hidden = !state.library?.wallpapers.some((wallpaper) => wallpaper.foreign);
  grid.replaceChildren();

  if (!state.library) {
    grid.append(element("div", "empty", "Scanning…"));
    return;
  }
  if (list.length === 0) {
    const message = state.library.wallpapers.length
      ? "Nothing matches these filters."
      : "No wallpapers found. Subscribe to some on the Steam Workshop, or check the status bar for what was detected.";
    grid.append(element("div", "empty", message));
    return;
  }

  for (const wallpaper of list) {
    const tile = element("button", "tile");
    tile.dataset.dir = wallpaper.dir;
    tile.title = wallpaper.blocked ? `${wallpaper.title}\n${wallpaper.blocked}` : wallpaper.title;
    tile.classList.toggle("selected", wallpaper.dir === state.selected);
    tile.classList.toggle("blocked", Boolean(wallpaper.blocked));
    tile.classList.toggle("running", wallpaper.dir === state.running || wallpaper.dir === state.wallpaper);

    const frame = element("div", "frame");
    if (wallpaper.preview) {
      frame.dataset.src = convertFileSrc(wallpaper.preview);
      if (wallpaper.preview.toLowerCase().endsWith(".gif")) frame.dataset.animated = "1";
      previewObserver.observe(frame);
    } else {
      frame.append(element("div", "no-preview", KIND_LABEL[wallpaper.kind] ?? "?"));
    }
    frame.append(element("span", `badge kind-${wallpaper.kind}`, KIND_LABEL[wallpaper.kind] ?? wallpaper.kind ?? "?"));
    if (wallpaper.dir === state.running) frame.append(element("span", "badge playing", "▶ Playing"));
    else if (wallpaper.dir === state.wallpaper) frame.append(element("span", "badge playing", "On desktop"));
    tile.append(frame, element("div", "caption", wallpaper.title));

    tile.addEventListener("click", () => select(wallpaper.dir));
    tile.addEventListener("dblclick", () => {
      if (!wallpaper.blocked) void simulate(wallpaper);
    });
    if (frame.dataset.animated) {
      tile.addEventListener("mouseenter", () => {
        if (frame.querySelector("img.live") || !frame.dataset.src) return;
        const live = element("img", "thumb live");
        live.src = frame.dataset.src;
        frame.append(live);
      });
      tile.addEventListener("mouseleave", () => frame.querySelector("img.live")?.remove());
    }
    grid.append(tile);
  }
}

function select(dir: string) {
  state.selected = dir;
  for (const tile of document.querySelectorAll<HTMLElement>(".tile")) {
    tile.classList.toggle("selected", tile.dataset.dir === dir);
  }
  renderDetails();
}

function option(value: string, label: string, current: string): HTMLOptionElement {
  const node = element("option", "", label);
  node.value = value;
  node.selected = value === current;
  return node;
}

function field(label: string, control: HTMLElement, hint = ""): HTMLElement {
  const row = element("label", "field");
  row.append(element("span", "field-label", label), control);
  if (hint) row.append(element("span", "field-hint", hint));
  return row;
}

// What the panel was last made from: a wallpaper that starts over for a new setting must not take the setting out of hand.
let detailed: unknown[] = [];

function renderDetails() {
  const panel = $("details");
  const wallpaper = byDir(state.selected);
  const now = [state.library, wallpaper, wallpaper?.dir === state.running, wallpaper?.dir === state.wallpaper];
  if (detailed.length && now.every((part, at) => part === detailed[at])) return;
  const same = detailed[0] === now[0] && detailed[1] === now[1];
  const settings = same ? panel.querySelector(".settings-place") : null;
  const scrolled = same ? panel.scrollTop : 0;
  detailed = now;
  panel.replaceChildren();
  if (!wallpaper) {
    panel.append(element("div", "details-empty", "Select a wallpaper to see its details. Double-click a playable one to play it in a window."));
    return;
  }

  const hero = element("div", "hero");
  if (wallpaper.preview) {
    const image = element("img");
    image.src = convertFileSrc(wallpaper.preview);
    image.alt = "";
    hero.append(image);
  } else {
    hero.append(element("div", "no-preview", KIND_LABEL[wallpaper.kind] ?? "?"));
  }

  const meta = element("div", "meta");
  meta.append(element("span", `badge inline kind-${wallpaper.kind}`, KIND_LABEL[wallpaper.kind] ?? (wallpaper.kind || "unknown")));
  if (wallpaper.rating) meta.append(element("span", "meta-item", wallpaper.rating));
  meta.append(element("span", "meta-item", SOURCE_LABEL[wallpaper.source]));

  const tags = element("div", "tags");
  for (const tag of wallpaper.tags) tags.append(element("span", "tag", tag));

  const isRunning = wallpaper.dir === state.running;
  const isWallpaper = wallpaper.dir === state.wallpaper;
  const unplayable = Boolean(wallpaper.blocked) || !state.library?.engine;
  const desktop = Boolean(state.library?.desktop);
  const set = element("button", isWallpaper ? "primary wallpaper stop" : "primary wallpaper", isWallpaper ? "■  Remove from desktop" : "Set as wallpaper");
  set.disabled = !isWallpaper && unplayable;
  set.addEventListener("click", () => (isWallpaper ? void removeWallpaper() : void setWallpaper(wallpaper)));
  const play = element("button", `${desktop ? "secondary" : "primary"} play${isRunning ? " stop" : ""}`, isRunning ? "■  Stop playing" : "▶  Play in a window");
  play.disabled = !isRunning && unplayable;
  play.addEventListener("click", () => (isRunning ? void stop() : void simulate(wallpaper)));

  const actions = element("section", "actions");
  if (desktop) actions.append(set);
  actions.append(play);
  if (wallpaper.blocked) actions.append(element("p", "blocked-reason", `Can't play: ${wallpaper.blocked}.`));
  else if (!state.library?.engine) actions.append(element("p", "blocked-reason", "The wallpaper-engine binary was not found — run `cargo build --release` in the repository."));

  panel.append(hero, element("h2", "title", wallpaper.title), meta);
  if (wallpaper.tags.length) panel.append(tags);
  panel.append(actions);
  if (!wallpaper.blocked) {
    const { dir, kind } = wallpaper;
    // The wallpaper's own come last: some have hundreds.
    const own = settings ?? renderSettings({ dir, kind, changed: () => settingsChanged(wallpaper), failed: showError });
    panel.append(renderOptions(), own);
  }

  const links = element("div", "links");
  const reveal = element("button", "link-button", "Show in folder");
  reveal.addEventListener("click", () => void revealItemInDir(`${wallpaper.dir}/project.json`).catch(showError));
  links.append(reveal);
  if (wallpaper.source === "workshop" && /^\d+$/.test(wallpaper.id)) {
    const workshop = element("button", "link-button", "Workshop page");
    workshop.addEventListener("click", () =>
      void openUrl(`https://steamcommunity.com/sharedfiles/filedetails/?id=${wallpaper.id}`).catch(showError),
    );
    links.append(workshop);
  }
  panel.append(links);

  if (wallpaper.description) {
    const description = element("details", "description");
    description.append(element("summary", "", "Description"), element("p", "", wallpaper.description));
    panel.append(description);
  }
  panel.append(element("div", "path", wallpaper.dir));
  panel.scrollTop = scrolled;
}

function renderOptions(): HTMLElement {
  const section = element("section", "options");
  section.append(element("h3", "", "Playback"));

  const fps = element("select", "select");
  fps.append(
    option("", state.library?.desktop ? "Automatic (60 on the desktop)" : "Display refresh rate", state.settings.fps),
    option("30", "30 fps", state.settings.fps),
    option("60", "60 fps", state.settings.fps),
    option("144", "144 fps", state.settings.fps),
    option("0", "Uncapped (no vsync)", state.settings.fps),
  );
  fps.addEventListener("change", () => {
    state.settings.fps = fps.value;
    saveSettings();
    applyToWallpaper();
  });

  const scale = element("select", "select");
  scale.append(
    option("", "Fit to display", state.settings.scale),
    option("1", "100% of canvas", state.settings.scale),
    option("0.75", "75% of canvas", state.settings.scale),
    option("0.5", "50% of canvas", state.settings.scale),
  );
  scale.addEventListener("change", () => {
    state.settings.scale = scale.value;
    saveSettings();
    applyToWallpaper();
  });

  const volume = element("select", "select");
  volume.append(
    option("0", "Muted", state.settings.volume),
    option("0.25", "25%", state.settings.volume),
    option("", "50%", state.settings.volume),
    option("0.75", "75%", state.settings.volume),
    option("1", "100%", state.settings.volume),
  );
  volume.addEventListener("change", () => {
    state.settings.volume = volume.value;
    saveSettings();
    applyToWallpaper();
  });

  const pauseFor = element("select", "select");
  pauseFor.append(
    option("maximized", "Maximized and full-screen apps", state.settings.pauseFor),
    option("fullscreen", "Full-screen apps and games only", state.settings.pauseFor),
    option("never", "Nothing", state.settings.pauseFor),
  );
  pauseFor.addEventListener("change", () => {
    state.settings.pauseFor = pauseFor.value;
    saveSettings();
    applyToWallpaper();
  });

  const assets = state.library?.install.assets;
  const weAssets = element("input");
  weAssets.type = "checkbox";
  weAssets.checked = Boolean(assets) && state.settings.weAssets;
  weAssets.disabled = !assets;
  weAssets.addEventListener("change", () => {
    state.settings.weAssets = weAssets.checked;
    saveSettings();
  });
  const assetsRow = element("label", "toggle");
  assetsRow.append(weAssets, document.createTextNode(" Use Wallpaper Engine's stock assets"));
  const assetsHint = assets
    ? assets.path
    : "No Wallpaper Engine install found, so the engine's own stand-ins are used.";

  section.append(
    field("Frame rate", fps),
    field("Render scale", scale, "Lower scale trades sharpness for frames on a GPU-bound scene."),
    field("Volume", volume, "Of the wallpaper's own music and sounds."),
    ...(state.library?.desktop ? [field("Pause the desktop for", pauseFor, "It also pauses while the screen is locked.")] : []),
    assetsRow,
    element("span", "field-hint", assetsHint),
  );
  return section;
}

function renderStatus() {
  const library = state.library;
  const install = $("status-install");
  const assets = $("status-assets");
  const engine = $("status-engine");
  if (!library) return;

  install.textContent = library.install.app ? "● Wallpaper Engine found" : "○ Wallpaper Engine not found";
  install.className = library.install.app ? "ok" : "warn";
  install.title = [library.install.app ?? "", ...library.install.notes, ...library.install.folders.map((folder) => `${SOURCE_LABEL[folder.source]}: ${folder.path}`)]
    .filter(Boolean)
    .join("\n");

  if (library.install.assets) {
    assets.textContent = library.install.assets.origin === "env" ? "Assets: WE_ASSETS" : "Assets: Wallpaper Engine";
    assets.title = library.install.assets.path;
    assets.className = "ok";
  } else {
    assets.textContent = "Assets: built-in stand-ins";
    assets.title = "No Wallpaper Engine asset tree found; scenes use the engine's own stand-in shaders and textures.";
    assets.className = "muted";
  }

  if (library.engine) {
    engine.textContent = `Engine: ${library.engine.origin === "repo" ? "repository build" : library.engine.origin}`;
    engine.title = library.engine.path;
    engine.className = "ok";
  } else {
    engine.textContent = "Engine: not built";
    engine.title = "Run `cargo build --release` in the repository, or set WALLPAPER_ENGINE_BIN.";
    engine.className = "warn";
  }

  const running = byDir(state.running);
  const status = $("status-running");
  status.replaceChildren();
  const entry = (text: string, action: string, act: () => Promise<void>) => {
    status.append(element("span", "pulse"), document.createTextNode(` ${text} `));
    const button = element("button", "link-button", action);
    button.addEventListener("click", () => void act());
    status.append(button);
  };
  const wallpaper = byDir(state.wallpaper);
  if (wallpaper) entry(`On the desktop: ${wallpaper.title}`, "Remove", removeWallpaper);
  if (running) entry(`Playing ${running.title}`, "Stop", stop);
}

function renderLog() {
  $("log-lines").textContent = state.log.join("\n");
  const pre = $("log-lines");
  pre.scrollTop = pre.scrollHeight;
}

function setLogOpen(open: boolean) {
  $("log").hidden = !open;
  if (open) renderLog();
}

let toastTimer = 0;
function showError(error: unknown) {
  const toast = $("toast");
  toast.textContent = String(error);
  toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (toast.hidden = true), 7000);
}

function renderAll() {
  renderGrid();
  renderDetails();
  renderStatus();
}

// Move the selection to the first wallpaper when the one selected is no longer listed.
function keepSelection() {
  const listed = accountWallpapers();
  if (!listed.some((wallpaper) => wallpaper.dir === state.selected)) state.selected = listed[0]?.dir ?? null;
}

async function refresh() {
  try {
    state.library = await invoke<Library>("library");
    state.running = state.library.running;
    state.wallpaper = state.library.wallpaper;
    keepSelection();
  } catch (error) {
    showError(error);
  }
  renderAll();
}

function playbackOptions() {
  const { fps, scale, volume } = state.settings;
  return {
    fps: fps === "" ? null : Number(fps),
    scale: scale === "" ? null : Number(scale),
    volume: volume === "" ? null : Number(volume),
    we_assets: state.settings.weAssets,
    pause_for: state.settings.pauseFor,
  };
}

async function setWallpaper(wallpaper: Wallpaper) {
  // In a window as well it would only play twice.
  if (state.running === wallpaper.dir) await stop();
  state.log = [`$ desktop ${wallpaper.dir}`];
  state.logOf = wallpaper.dir;
  $("log-title").textContent = `Desktop output — ${wallpaper.title}`;
  state.wallpaper = wallpaper.dir;
  try {
    await invoke("set_wallpaper", { dir: wallpaper.dir, options: playbackOptions() });
  } catch (error) {
    state.wallpaper = await invoke<string | null>("wallpaper").catch(() => null);
    showError(error);
  }
  renderLog();
  renderAll();
}

async function removeWallpaper() {
  state.wallpaper = null;
  await invoke("remove_wallpaper").catch(showError);
  renderAll();
}

async function simulate(wallpaper: Wallpaper, inPlace = false) {
  const options = { ...playbackOptions(), in_place: inPlace };
  state.log = [`$ simulate ${wallpaper.dir}`];
  state.logOf = wallpaper.dir;
  $("log-title").textContent = `Output — ${wallpaper.title}`;
  // Set first: a scene that fails at once can report its output and exit before `invoke` returns.
  state.running = wallpaper.dir;
  try {
    await invoke("simulate", { dir: wallpaper.dir, options });
  } catch (error) {
    state.running = null;
    showError(error);
  }
  renderLog();
  renderAll();
}

async function stop() {
  await invoke("stop_simulation").catch(showError);
  state.running = null;
  renderAll();
}

function wireToolbar() {
  const search = $<HTMLInputElement>("search");
  search.addEventListener("input", () => {
    state.query = search.value;
    renderGrid();
  });
  for (const chip of document.querySelectorAll<HTMLButtonElement>("#kinds .chip")) {
    chip.addEventListener("click", () => {
      state.kind = chip.dataset.kind ?? "";
      for (const other of document.querySelectorAll(".chip")) other.classList.toggle("active", other === chip);
      renderGrid();
    });
  }
  const playable = $<HTMLInputElement>("playable");
  playable.addEventListener("change", () => {
    state.playableOnly = playable.checked;
    renderGrid();
  });
  const accounts = $<HTMLSelectElement>("accounts");
  accounts.value = state.settings.allAccounts ? "all" : "mine";
  accounts.addEventListener("change", () => {
    state.settings.allAccounts = accounts.value === "all";
    saveSettings();
    keepSelection();
    renderAll();
  });
  const sort = $<HTMLSelectElement>("sort");
  sort.addEventListener("change", () => {
    state.sort = sort.value;
    renderGrid();
  });
  $("refresh").addEventListener("click", () => void refresh());
  $("log-toggle").addEventListener("click", () => setLogOpen(Boolean($("log").hidden)));
  $("log-close").addEventListener("click", () => setLogOpen(false));

  document.addEventListener("keydown", (event) => {
    const typing = event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement;
    if (event.key === "/" && !typing) {
      event.preventDefault();
      search.focus();
    } else if (event.key === "Escape" && document.activeElement === search) {
      search.blur();
    }
  });
}

// A page is told of its settings by the engine. A scene is made with them, and starts over behind the one that is seen.
const RESTART_AFTER = 400;
let restart = 0;
function settingsChanged(wallpaper: Wallpaper) {
  if (wallpaper.kind === "web") return;
  window.clearTimeout(restart);
  restart = window.setTimeout(() => {
    if (state.running === wallpaper.dir) void simulate(wallpaper, true);
    if (state.wallpaper === wallpaper.dir) void setWallpaper(wallpaper);
  }, RESTART_AFTER);
}

// The settings for the desktop count at once, for what is on it already.
function applyToWallpaper() {
  const wallpaper = byDir(state.wallpaper);
  if (wallpaper) void setWallpaper(wallpaper);
}

async function wireSimulationEvents() {
  await listen<{ id: string; code: number | null }>("wallpaper-exit", async ({ payload }) => {
    if (payload.code !== 0) {
      showError(`${byDir(payload.id)?.title ?? payload.id} could not go on playing on the desktop — see Output.`);
      setLogOpen(true);
    }
    // One that ended may have made way for another, or started over.
    state.wallpaper = await invoke<string | null>("wallpaper").catch(() => null);
    renderAll();
  });
  const print = ({ payload }: { payload: { id: string; line: string } }) => {
    if (payload.id !== state.logOf) return;
    state.log.push(payload.line);
    if (state.log.length > LOG_LIMIT) state.log.splice(0, state.log.length - LOG_LIMIT);
    if (!$("log").hidden) renderLog();
  };
  await listen("simulation-output", print);
  await listen("wallpaper-output", print);
  await listen<{ id: string; code: number | null }>("simulation-exit", ({ payload }) => {
    if (payload.id !== state.running) return;
    state.running = null;
    state.log.push(`[exited${payload.code === null ? " on a signal" : ` with code ${payload.code}`}]`);
    if (payload.code !== 0) {
      showError(`${byDir(payload.id)?.title ?? payload.id} stopped unexpectedly — see Output.`);
      setLogOpen(true);
    }
    renderLog();
    renderAll();
  });
}

async function start() {
  wireToolbar();
  renderAll();
  await wireSimulationEvents();
  await refresh();
}

void start();
