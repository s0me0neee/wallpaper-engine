# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
cargo build --release          # always: one scene_example2 frame is 1.5s release vs 19.6s debug
cargo test                     # ~300 tests, all unit tests inside src/
cargo test <substring>         # single test, e.g. cargo test blend_mode_comes_from_the_first_pass
cargo clippy --all-targets     # must be clean: clippy::pedantic is deny, as are unwrap_used/panic/todo/exit
```

`cargo clippy` is not advisory here — `[lints.clippy]` in `Cargo.toml` denies `pedantic`, so a
pedantic lint is a hard error. Where a lint is genuinely wrong for the code (bounded pixel/mesh
arithmetic, for instance), the codebase scopes it off with `#[expect(..., reason = "...")]` rather
than loosening the crate lint level. Follow that.

**Do not run `cargo fmt`.** There is no `rustfmt.toml` and the codebase is not rustfmt-clean with
default settings — `cargo fmt` would reflow ~3200 lines. Match the surrounding style (wide lines,
up to ~120 chars) by hand.

Build needs the ffmpeg development libraries (`brew install ffmpeg`, or the distro's `ffmpeg` package on Linux); `ffmpeg-next`'s major version
tracks ffmpeg's own, so 9.x means ffmpeg 9.

On Windows the toolchain is msys2's ucrt64 (`x86_64-pc-windows-gnu`): `pacman -S
mingw-w64-ucrt-x86_64-{ffmpeg,pkgconf,clang}` (after a full `pacman -Syu`; msys2 refuses partial upgrades), and
`LIBCLANG_PATH=C:\msys64\ucrt64\bin` for bindgen, which does not find libclang on `PATH`. `.cargo/config.toml`
keeps `windows.h` out of the ffmpeg bindings (its comment says why). `simulate` runs there on a WGL context from
its window; a scene `export` does not, since its headless context is EGL, which Windows lacks. The
two tools for native-WE references are `tools/we_capture_win.py` and `tools/we_compare.py` (both run under msys2's
`python` with `python-numpy`/`python-pillow`); on Windows each dump flashes `simulate`'s window, since there is no
Hyprland rule to hide it. Do not run them under msys2's `timeout` from Git Bash: it drops `WE_ASSETS`.

Rendering is plain GL 3.3 core throughout — no Metal, no compute, nothing above 3.3 (see
`render/particles.rs` on why `glDrawArraysInstancedBaseInstance` is out) — so the renderer itself is
portable. Only the *context* is per-platform, and only for the headless `export` path
(`render/gpu.rs`): CGL rejects surfaceless and pbuffer surfaces, so macOS anchors to a never-shown
one-pixel `NSWindow`, while everything else takes an EGL pbuffer, with the AppKit crates scoped to
macOS in `Cargo.toml`. `simulate` takes its context from a real window via `glutin-winit` and is
portable already. Both have been built and run on Linux too (Hyprland/Wayland, Mesa on Iris Xe): the
EGL pbuffer `export` and a `simulate` dump work unchanged once winit/glutin-winit get their Linux
windowing features, which `Cargo.toml` enables for non-macOS Unix only.

### The library UI (`ui/`)

```bash
cargo build --release                      # the UI launches this build's `simulate`
cd ui && pnpm install && pnpm tauri dev    # or `pnpm tauri build --debug --no-bundle`
(cd ui/src-tauri && cargo clippy --all-targets && cargo test)
```

A Tauri 2 app (vanilla TS front end, pnpm) and its own crate, not a workspace member, with the same
clippy lints. It lists what Wallpaper Engine would — Steam's Workshop folder for app 431960 in every
library (`steamlocate`), plus WE's `projects/myprojects` and `projects/defaultprojects` — and runs
`wallpaper-engine simulate` as a child process, one at a time, its output in the Output drawer. Stock
assets come from `WE_ASSETS`, else `<WE install>/assets`, else none, and then the child also has
`WE_ASSETS` removed so "stand-ins" means stand-ins. The engine binary is `WALLPAPER_ENGINE_BIN`, else
beside the UI executable, else this repo's `target/release`, else `PATH`. "Set as wallpaper" (Windows) runs `desktop`, which goes on
when the app is closed (`background.rs`): the engine is asked what plays, and its output goes to a file. The bundled default projects are unpacked scenes with no `scene.pkg`,
so they list as unplayable.

Each wallpaper's own settings (`ui/src/settings.ts`, plan.md §4.55) are kept as `{"name": value}` in the app's data folder and reach the engine
with `--properties FILE`. A page hears of a change while it plays; a scene is started again, in a window with `--in-place`. Conditions and labels
are workshop content: `condition.ts` reads the former without evaluating them, and labels are rebuilt from a list of tags.

### Debugging subcommands

The CLI carries the tools each layer was built with; reach for them before adding new scaffolding.

```bash
cargo run --release -- info    papers/scene_example2      # what a wallpaper is, and what we can't render
cargo run --release -- unpack  papers/scene_example2/scene.pkg -o /tmp/s2
cargo run --release -- tex     /tmp/s2/materials -o /tmp/tex   # .tex -> PNG, incl. the effect masks
cargo run --release -- shaders papers/scene_example2 -o /tmp/glsl  # preprocess only, no GPU needed
cargo run --release -- simulate papers/scene_example2      # live window
cargo run --release -- desktop  papers/scene_example2      # same renderer, as the desktop background
```

`desktop` is `simulate` in a window the window server treats differently (`desktop.rs`): borderless,
one level below the desktop icons, click-through, on every Space, from a process with no Dock icon.
It has no title bar and never becomes key, so Ctrl-C in its terminal is how it stops. On Windows (`desktop/explorer.rs`, plan.md
§4.54) it is a child of Explorer's `Progman`, between the icons and the picture; `desktop-stop` ends it, `desktop-playing` names
it, and starting another replaces it. `SwapBuffers` shows nothing there, so frames go through a Direct3D swap chain the
compositor holds (`desktop/canvas.rs`). `PrintWindow` and screen recorders do not tell what is on the desktop: record a DWM thumbnail
of `Progman`. It draws at 60 fps unless told, and `--pause-for never|fullscreen|maximized` says what it pauses for. Linux needs
another mechanism and it says so rather than opening an ordinary window.

Both live subcommands take `--fps`, `--scale` and `--resolution WxH` (render for a screen of that size
instead of the display), and both pause entirely while the window is occluded (plan.md §14.5). `--fps
0` drops vsync too, so it shows how fast a scene can actually go. The startup report names the GL
renderer: `prime-run` alone does not move `simulate` to the RTX, since it only sets the GLX/Vulkan
offload variables and the context is EGL — add
`__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` (what `we_bench --gpu
nvidia` does). The frame rate defaults to the display's refresh rate because vsync does
*not* enforce one here — uncapped, `scene_example2` measured 120 fps on a 60 Hz panel, i.e. half of
every frame's GPU time spent on pixels the display had no opportunity to scan out. `--fps 0` removes
the cap; `--scale` trades sharpness for frames and is the only lever that helps a GPU-bound scene.

The two modes size their render target from different things (§14.6). `desktop` takes **the screen**
as its target and crops the canvas to it (`compose::Framing::Cover`), so it covers the screen 1:1 and
never renders the part of the canvas that falls outside it. `simulate` takes the **canvas**, fitted
inside the display by its tighter side (`Framing::Whole`), and lets the window letterbox. `--scale`
and `SIMULATE_SCALE` stay a fraction of the *authored canvas* in both modes — §4.22's comparison
method depends on `SIMULATE_SCALE=1` meaning exactly that — so passing either gives up the crop.

The fps line accounts for the *whole* frame — `cpu` (which nests `upload`), `gpu`, `present`, `swap`
and `loop`. `gpu` is only the cost of *issuing* commands; because GL is asynchronous, the GPU is
actually waited on at `present`, the first touch of the default framebuffer. `longest` is the longest wait between two frames, which an average hides. A frame that is slow
with a large `present` is GPU-bound on scene work, not on the blit. `SIMULATE_PROFILE=1` adds two
lines under it: GPU milliseconds per layer chain/composite/particle draw (GL timestamp queries,
read three frames late) and CPU milliseconds per layer's refresh. The CPU figures run inside rayon,
which lets a layer's time include work it stole from other layers; the process's CPU is the honest
total.

On Wayland winit has no primary monitor, so the size and refresh cap come from the first listed one.
This laptop's panel is 240 Hz, which is therefore `simulate`'s default cap; pass `--fps 60` to match
Wallpaper Engine's own default.

`simulate` has a headless dump hook, which is the fastest way to verify a rendering change:

```bash
SIMULATE_DUMP=/tmp/frame.png SIMULATE_TIME=2.6 cargo run --release -- simulate papers/scene_example2
```

It renders the composited frame at a pinned `g_Time` through the *live* pipeline, writes it, and
exits. Its startup lines also report any layer whose effect chain failed to compile — a chain silently dropping is the failure mode this catches.
It also reports how many of the scene's scripts failed and why; `SIMULATE_CLOCK=<unix seconds>`
pins the scripts' wall clock (`Date`, `engine.timeOfDay`) so a clock or time-of-day scene can be
compared against a capture taken at that moment (it pins `Math.random` too), `SIMULATE_CLICK=<secs>`
clicks at `SIMULATE_CURSOR=x,y` (fractions of the canvas), and `SIMULATE_TRACE=1` prints every scripted
value at the dumped frame. `SIMULATE_MEDIA=<json>` pins the song that media scripts hear (`media::pinned`), which a dump otherwise never
does; `SIMULATE_MEDIA=off` keeps a window from listening to the machine's player (Windows only so far).
`SIMULATE_AUDIO=<sound file>` pins what a scene hears, from time 0 (a dump otherwise hears nothing), and `SIMULATE_AUDIO=off` keeps a window
from listening to the machine's output. A window plays the wallpaper's own music and sounds: pass `--mute` when measuring, or `--volume LEVEL` (0.5 is WE's).

`export` on a scene writes only `still.png` and honours only the *first* `--frame`; the repeated
`--frame` and video options apply to video wallpapers.

## Architecture

### Routing

`project.json`'s `type` field selects the whole downstream pipeline (`project.rs`, `Kind`). Case is
not normalized by Wallpaper Engine, so parsing lowercases first. Video wallpapers already contain a
finished loop, which `export` packages directly and `simulate` plays as a scene of one layer (`scene/film.rs`); Scene
wallpapers are rendered; Web ones are shown by `WebView2` (`web/`, Windows only so far, `simulate` only); Application is not built.

### The scene resolution chain

Everything a scene needs is inside `scene.pkg`, so `scene/` never touches the filesystem beyond
opening that archive (`pkg.rs`, a flat path→(offset,length) table over one data blob) — except that
`Archive::read` falls back to WE's `assets/` (`--we-assets`/`WE_ASSETS`) for a stock file a pass names
and the package never shipped; `contains` stays package-only.

```
scene.json  →  models/*.json  →  materials/*.json  →  materials/*.tex
 (objects,        (material,        (shader, blending,     (tex.rs: DXT/LZ4/
  layer order)     puppet?)          texture slots)         raw payloads)
```

`scene/model.rs` is the serde layer for all of it. It deliberately parses fields the renderer does
not use yet — discovering their shape is most of the work — hence the module-wide `allow(dead_code)`.
Numbers arrive both as JSON numbers and as `"3840.00000 2160.00000 0.00000"` strings, sometimes for
the same concept, so `Vec3` has a custom deserializer.

### Two render paths over one preparation phase

`scene/compose.rs` owns the time-independent groundwork and splits into two halves on purpose:

- `prepare_static` — decode every layer texture, parse every puppet mesh, resolve every particle
  placement. Runs **once**.
- `animate` — turn that into one frame: `warp_frame` re-skins each puppet, particles re-simulate.
  Runs **per frame**.

`prepare` is the two back to back, for one-shot callers. On top of that:

- `scene/render.rs::render_frame` — the GPU path. Per visible image layer: run *that layer's own*
  effect chain over its texture, then alpha-composite the processed layers in scene order honouring
  each layer's blend mode. Used by `export`.
- `compose::render` — flattens layers with no effects at all. The fallback, and what reports
  `omissions` (the list of things a still cannot represent).
- `simulate.rs` — the live window. Calls `prepare_static` + `prepare_effect_chain` once when the
  window opens, then per frame re-skins puppets, re-simulates particles, uploads the fresh images,
  re-runs each layer's compiled chain, and composites on the GPU.

An `EffectChain` is compiled once and redrawn at any `g_Time` without touching the archive, the
preprocessor or the GL compiler again — that split is why the live simulator is viable.

`simulate` departs from `export` in ways that are only about speed (plan.md §14.7), each checked to
leave the frame the same or closer to WE: puppets are skinned on the GPU (`render/skin.rs`) and 4:2:0
videos converted on it (`render/yuv.rs`); particles resume each frame from a per-layer `SimCache` on a
fixed 1/60 s grid, where `export` re-integrates from birth; a still layer runs its chain at
WE's effect resolution, its authored size (`StaticImage::effect`); a chain that reads no `g_Time` is drawn once; a masked
stock `waterwaves`/`twirl` pass over a still base redraws only inside its mask; and a layer that is
hidden or at zero alpha skips its work entirely unless another chain samples it.

### Driven values: scripts and keyframe tracks

Any value in `scene.json` can be a script (`{"script": …, "value": …}`) or a keyframe track
(`{"animation": …}`) instead of a number. The loader keeps both, by dotted path, on the object
(`Object::scripts`, `Object::tracks`) and otherwise freezes the value at the published one, which is
all `export` uses. `simulate` runs them: `scene/scripting.rs` hosts every script of the scene in one
QuickJS context (`scripting.js` is WE's host API — `engine`, `thisLayer`, `thisScene`, `shared`,
`WEMath`/`WEVector`/`WEColor`, timers, a pinnable clock), each wrapped in a function of its own as a
module would be. Every frame it steps them, reads each layer's `visible`/`alpha`/`origin`/`scale`/
`angles`/`text` back, plays the tracks over that, and re-resolves the parent chain; effect uniforms
(`effects.N.passes.M.constantshadervalues.KEY`) reach the chain through `render_with`, over the
pass's preset. Scripts see `angles` in degrees. A script that
throws or overruns its budget is dropped and its value stays where it was.

### The shader pipeline

Packaged shaders `#include "common.h"`, which ships with the Wallpaper Engine *program*, not with
any wallpaper — and is not ours to redistribute. So:

- `shader/shim.rs` — our own replacement headers, written from measured usage (exactly fourteen
  identifiers across the corpus are called but neither declared locally nor part of GLSL). They live
  beside the module as real `.glsl` files. `--we-assets` on the `shaders` subcommand reads a real
  install instead, for verification.
- `shader/preprocess.rs` — expands includes (`glsl-include`), injects the pass's chosen combo values
  as `#define`s, and rewrites GLSL 1.20-era spellings. Targets `#version 330 core`, not newer,
  because `sample` became reserved in GLSL 4.00 and five corpus shaders use it as a local.
  Conditionals are left to the driver's own compiler.
- `shader/annotations.rs` — parses the JSON metadata in shader comments
  (`uniform float g_Speed; // {"material":"speed","range":[0.01,50]}`). This drives everything:
  uniform↔material binding, and which combos exist and their defaults.
- `shader/bind.rs` — resolves material values onto uniforms, and derives combo values from which
  texture slots are bound.
- `shader/hlsl.rs` — workshop shaders are written against HLSL's looser conversions. `relax` always
  runs typed, lexical fixes (truncation on assignment, bool in arithmetic, `%` on floats, …); when a
  pass still fails to compile, `render::compile_or_repair` retries it through `hlsl::repair`, which
  first resolves the `#if`s with `glsl-lang-pp` (so a local has one type) and then applies rewrites
  that are only safe on a shader already known to fail (bare `g_TextureNResolution` → `.xy`, runtime
  local `const`, `mix(vec4, vec3)`, `int *= float`, texture coordinates past `.xy`).

`mul` puts the matrix on the left (HLSL convention). Getting this wrong is silent corruption; there
is a dedicated test.

### Format conventions that are easy to get wrong

These were each a real bug. They are not guessable from the file format alone — the corpus is the
evidence.

- **Effect texture slots are indexed by slot number.** `EffectPass::textures[1]` is `g_Texture1`;
  entry 0 is a null placeholder for `g_Texture0`, which is always the previous pass. It is *not*
  offset by one. Two passes pin this down: `shake` writes `util/white` at index 2 and
  `godrays_downsample2` writes `util/clouds_256` at index 2, each the declared default of that
  shader's own `g_Texture2`.
- **A sampler's annotation can name a combo** (`{"mode":"opacitymask","combo":"MASK"}`) that must be
  1 exactly when that slot is bound. Leaving a mask unbound does not merely skip the mask — the
  shader falls back to `mask = 1.0` and applies the effect to the *whole layer*. One layer in
  `scene_example2` stacks twelve masked `waterwaves` passes, so unmasked they warp the whole
  character.
- **`_rt_*` names are runtime render targets, not files in the package.** Reading one as
  `materials/<name>.tex` fails and drops that layer's entire chain.
  `_rt_imageLayerComposite_<id>_<slot>` is the layer's pre-effect image, which a `godrays`/`shine`
  `*_combine` pass blends its rays back over; it binds to the chain's base image and is kept
  symbolic (`PassTexture::LayerBase`) because puppet and particle layers re-upload that image every
  frame — as does any slot that resolves to it another way, such as the combine pass's `previous`
  bind. Unknown `_rt_*` names fall back to the shader's annotation default rather than failing.
- **RG88 is two channels, not grey and alpha.** WE samples it as `(R, G, 0, 1)`; every RG88 in a
  124-texture library survey is a `shake`/`waterflow` flow map read as `.rg`, and decoding it as
  luminance-alpha collapsed every flow onto the diagonal.
- **Combo defaults must be merged across both stages.** A combo's `[COMBO]` default is typically
  declared only in the fragment shader but governs the vertex shader too; defaulting it
  independently per stage makes the program fail to link.
- **Puppet local transforms are `translate · rotate · scale`** (`scene/puppet.rs`). Pose translations
  are local to the parent and accumulate through the hierarchy; verified by checking that each bone's
  accumulated world position lands on the centroid of the vertices it weights. Clip frame 0 is the
  bind pose, so `t=0` must skin to an exact identity. The scale channel is not decorative — eye-blink
  clips squash `scale_y` to ~0 and barely touch translation or rotation.
- **A raw or DXT `.tex` is stored padded** (`texture 3840x2176` for `image 3840x2160`), with the
  image in the top-left. `decode_rgba` crops to the image; puppet UVs are in image space too. Stretching
  the padding into the layer rect squashed ex4 and ex5 by up to 1.5 % (plan.md §4.28). Embedded
  png/jpg payloads carry their own size and were never affected.
- **`g_TextureNResolution` is `(w, h, w, h)`.** The two halves differ only for atlas-packed
  textures, which nothing here produces. For a texture derived from the layer it is WE's size, not
  ours: WE sizes effect buffers from the layer's authored `size`, and some shaders build coordinates
  from it, so a chain rendered at display size reports `size × texel_scale` (plan.md §4.29).
- **`_rt_imageLayerComposite_<id>` may name another layer**, usually a hidden one kept only as a source
  (20 of 31 uses in the library). Such layers are prepared anyway (`StaticScene::sources`), finished
  first each frame (`compose::source_order`), and bound as `PassTexture::Layer(id)`.
- **A composition layer keeps its whole rectangle**, even far past the canvas: its effects run in its
  own texture coordinates, and clipping it re-maps them (plan.md §4.32, ex4's moon).
- **An RG88 particle sprite is grey + alpha**, unlike an RG88 flow map read by a shader (`sprite.rs`).
- **Package JSON may carry trailing commas** (WE's own `fluidsimulation/effect.json` does): asset JSON
  goes through `crate::json::from_slice`, not `serde_json`.
- **Camera parallax is not at rest with the cursor centred.** WE pushes each *root* layer away from the
  focus point by `amount * parallaxDepth * (origin - focus)`; children follow their root and their own
  depth is ignored (plan.md §4.33, `compose::Parallax`).
- **`angles.z` turns counter-clockwise on screen** (scene space is y-up), and a parent's roll turns its
  children's offsets as well as their quads. Both were wrong until a −15° text group in 3470764447 leaned
  the other way from WE's (plan.md §4.34).
- **`parallaxDepth` left out is 1, not 0**; WE writes zeros out. Centred text sits with its baseline half the ascent
  below its origin, advances are whole layer units, and its texture includes `padding` (plan.md §4.39).
- **An effect that moves the quad's corners works in layer units about the centre, y up**, not clip space (§4.39).
- **Text is sized from `pointsize`**, em = 300/72 × pt in layer units, and is neither fitted to nor clipped by
  its box (plan.md §4.34).
- **A user-bound value comes from `project.json`** (`general.properties`), coerced to the shape of the
  published value; a hidden parent hides its children; a particle's object scale stretches its
  sprites per axis.
- **`g_TexelSize` is one texel of the canvas**, whatever buffer a pass reads, and `g_Screen` is the canvas's
  `(width, height, aspect)`. Unset they are zero, and shaders divide by them: `bokeh_blur` went NaN and the layer flat
  (3498185307, 3358871872), `light_pillar` drew nothing (3849031099).
- **A particle preset's `flags & 4` means perspective**: near particles are larger, quicker and off to the side, and the
  system tilts about all three `angles`. Oscillator frequencies are radians a second, and `colorrandom` rolls one number
  for all three channels (plan.md §4.39).
- **A particle layer's `origin` can be scripted too**, and the emitter follows it: 3448877775's `zzz` sits at the
  pointer, not at the origin in the file, which is over the girl's head.
- **Puppets skin against the skeleton's own bind matrices**, which are parent-relative; clip frame 0
  usually repeats them, but a piece moved after binding does not (3340796436's girl). Frames carry euler
  X/Y too, which a flat mesh shows as an axis flip — 3490034653's halo is bound turned half way about X.
- **`attachment` names an `MDAT0001` point, not a bone** — bones are unnamed throughout the library. The
  point is a bone plus an offset; a child hangs from it (3492627662's hair and hand).
- **A `"shape": "quad"` object is a transparent square as tall as the canvas**, composited additively: WE's light
  shafts, whose `DIRECTDRAW` pass draws the rays itself.
- **A sampler's annotation default can be a real file** in WE's assets (`gradient/gradient_iridescent`);
  as a black stand-in it coloured `lightshafts`' rays black.
- **A composition layer owns its children**: they are drawn into it, over a copy of the frame (over nothing with
  `copybackground: false`), and its effects reach them (3438699689 hides its HUD that way).
- **A puppet's effects run on its flat texture**, and the mesh then draws the result: masks are painted over the layer's
  rectangle, not the deformed raster with its margin. What the mesh draws is premultiplied (plan.md §4.38).
- **`alignment` places image layers as well as text**: the named edge or corner sits at `origin`, and scale and roll
  are about that point.
- **A `REFRACT` particle shows the frame behind it**, bent by the normal map in slot 1; a white sprite is otherwise
  invisible. Particle quads are half their `size` across.
- **An object's `rate` override is how fast its particle system plays**, children included, not how much it emits; `speed`
  scales velocity and spin. A sprite sheet plays `sequencemultiplier` times in a particle's life, not by its frame times,
  each frame fading into the next (plan.md §4.41).
- **A negative scale mirrors what a layer's effects made**, not the picture they start from: masks and centres are the
  picture's own (`compose::flips`, plan.md §4.41).
- **An emitter's `sign` names a side whatever its size**, one without `distancemax` reaches 256, and a preset's `flags & 2` cuts
  between sheet frames instead of fading. WE's other defaults are in plan.md §4.42, measured.
- **`colorn` moves a preset's colours in hue, saturation and value** by what takes the preset's own colour to it; it does not
  multiply them (`particle::Dye`, plan.md §4.42). Scenes before version 5 multiply as well.
- **Textures shrink through the smaller copies in the `.tex`**; a texture without them aliases in WE too.
- **Perspective particles do not fade near the camera**: they are whole up to 5 units from it, and then gone.
- **Text is shaped (`GPOS` kerning) and a line's width ends at its last glyph's ink**, so a full-width bracket pulls centred text
  aside. Text with effects is drawn at the layer's own size first (plan.md §4.42).
- **Without `perspectiveoverridefov`, perspective particles are seen at 95°**, not at the scene's `fov` (§4.41, inferred).
- **A particle system's `starttime` is a head start, not a delay**, and `alphafade`'s times are fractions of a life:
  in until `fadeintime`, out *from* `fadeouttime` (plan.md §4.39).
- **A child particle system has its own `origin`/`scale`/`angles`/`probability`**, and `eventspawn`/`eventdeath` start
  it where a parent's particle is born or dies. An element with `audioprocessingmode` does nothing in silence.
- **A `.tex` without the `ClampUVs` flag (2) repeats**, and a layer whose material names a shader of its own (`flag`,
  `tint`) runs it before its effects.
- **Parent transforms combine as matrices**: a child turned inside an unevenly scaled parent scales along its own axes.
- **No `orthogonalprojection` means a 3D scene**, seen through its camera *object*, not `scene.camera`; only opaque
  models write depth (plan.md §4.40, `compose::Eye`, `scene/mesh.rs`, `render/mesh.rs`). `export` refuses one.
- **A particle preset with no `renderer` draws plain sprites; an empty list draws nothing.** A child's `maxcount` is how many
  copies run at once, and each system has its own head start (plan.md §4.43).
- **`turbulence` is one field for every system**, WE's own simplex noise with a slip in it (`simplex::flow`), and its push varies
  from place to place. An object's `count` is how often particles come, not how many there may be (plan.md §4.44).
- **A text's effects start from the frame beneath it with the glyphs on it**, alpha squared; `systemfont_` names are Windows
  font files, and `outline`, `spacing` and `opaquebackground` are in layer units (plan.md §4.44).
- **A text with `ledsource` or a `colorBlendMode` goes by that same buffer without any effect**, so at alpha 0.4 it shows at
  0.064 (`model::text_buffered`, plan.md §4.45). An image does not.
- **A particle control point with `flags & 1` is the pointer**: an emitter there is a mouse trail, and `simulate` moves particles, shaders and
  parallax with the live pointer (`simulate::Pointer`, plan.md §4.47).
- **An album cover is cut to the shape of the texture it replaces** (`usertextures`, `$mediaThumbnail`), never stretched; scripts hear of the song
  once a second (`media.rs`, plan.md §4.46).
- **A layer turned about x or y is flattened and slanted**, `Rz · Ry · Rx`, parents first (`Anchor::slant`), and a script's single number for a
  `scale` sets every axis, sign included (plan.md §4.46).
- **Layers lie at fractions of a pixel** (`StaticImage::place`); rounding them cost up to 7 dB. Composition layers alone stay on whole
  pixels, and a canvas of the screen's shape but for rounding covers it (plan.md §4.45).
- **`g_PointerPosition` is y down, `g_ParallaxPosition` y up**, and an effect finds the pointer on its layer through
  `g_EffectTextureProjectionMatrixInverse`, which is therefore not the identity (plan.md §4.43).
- **A checkbox bound to a vector changes nothing**: 3416928710 ties its ring's `origin` to the switch that shows it.
- **Particle colour is capped at 1 before alpha unless the scene is HDR**; text there keeps a `brightness` over 1.
- **An effect pass with `"command": "copy"` keeps a buffer for the next frame** (`motionblur`), and one with `swap` makes two trade places.
- **An image whose material sets `LIGHTING` is lit by the scene's light objects** (`scene/light.rs`).
- **`vortex` turns clockwise for a positive speed and is not divided by the radius**, so stars turn through like angles, and a `sphererandom` naming no
  `directions` fills a flat disc (plan.md §4.40).
- **A particle preset's `flags & 1` means world space**: the object's scale and turn apply to where and how fast a
  particle is born, not to its size (plan.md §4.40). A sphere emitter's `directions` do not shape its launch speed.
- **WE's audio bands are not a plain spectrum**: no window, weighted by frequency, over a slowly falling peak, and after the volume slider (`audio.rs`, plan.md §4.48).
- **A sound layer is as loud as its `volume` squared**, a one-channel file twice that; a video wallpaper's sound goes by WE's setting unsquared.
- **A video that names no colour matrix is BT.709 past 576 rows**, BT.601 up to there.
- **Every pass of a chain but the last draws at the layer's authored size**, the last at its size on screen (`ChainBase::shown`).
- **An effect that reads a buffer before drawing it finds last frame's** (`render::carried_over`), and `fit` only ever shrinks a buffer (plan.md §4.48).
- **A lamp with `castvolumetrics` is a layer**, a ball of lit air in the lamp's place among the others (`light::haze`, plan.md §4.49).
- **A keyframe tangent's `x` is a share of half the way** to the next key, its `y` in the value's units (`model::ease`, plan.md §4.50).
- **`hdr` counts only together with `bloom`** (`model::parse_scene`).
- **Videos decode on a thread of their own**, ahead and across the loop, and a film's sound goes by the picture's clock (`video::Playback`, `Wish::at`, plan.md §4.52).
- **A web page is told its settings once, right after `load`**, hears audio 30 times a second as 128 numbers, and has one listener per kind of media news
  (`web/host.js`, plan.md §4.53). It gets files of its own folder only. `SIMULATE_DUMP`, `SIMULATE_TIME` (seconds after it loaded), `SIMULATE_AUDIO` and `SIMULATE_MEDIA`
  work there too. A recording of a page that stands still never ends: give a test page something that moves.
- **A particle's angle given as one number is a turn about z**, not about all three axes (`particle::about_z`, plan.md §4.51).
- **Scripts add layers** (`createLayer`): they are found by running the scripts once beforehand (`scene/made.rs`), and a layer's vectors are copies both ways.
- **A comment after `#if` is not part of the condition**: `#if TEX //if there's a texture` must not
  `#define s 0`.

### Verification

`papers/` holds a six-wallpaper corpus (two each of scene/video/web) and each wallpaper ships its own
`preview.gif`/`preview.jpg` — the ground truth for what a render *should* look like. The established
standard is that "looks about right" is not a test (plan.md §12): prefer a number. Useful moves,
all used before:

- dump frames with `SIMULATE_DUMP` and compare regions against the preview with
  `ffmpeg ... -filter_complex "[0]crop=...[a];[1]crop=...[b];[a][b]psnr"` — motion in a region that
  should be still is measurable as a PSNR delta;
- decode the effect masks with the `tex` subcommand to see what area an effect was *meant* to touch;
- watch the `simulate` startup report for chains that stopped compiling.

Performance is compared the same way (plan.md §14.7): `tools/we_bench.py <ids or dirs>` plays a
scene in WE and in `simulate` on the same headless output, size and frame cap, pinned to the same
GPU, and reports each one's fps (WE's from Wine's `WINEDEBUG=fps` channel), GPU busy time from DRM
fdinfo, and CPU; `--uncapped` adds ours with no cap, `--only ours` skips WE, `--profile` keeps the
per-layer lines. This machine has an RTX 3060 beside the Iris Xe, and DXVK puts WE on the RTX unless
`DXVK_FILTER_DEVICE_NAME` says otherwise, so a comparison that does not pin it is not a comparison.
A window on a `special:` workspace counts as occluded and `simulate` pauses there, so measure on the
headless output, never in a hidden workspace.

For a rule rather than a look, play WE a scene of a few plain squares with known values and read the numbers back (§4.42).

WE's own `log.txt`, in its install folder, names every script and shader it could not run: look there before chasing one of ours.

The strongest reference is native Wallpaper Engine itself, run under Proton on Linux (plan.md
§4.32). `tools/we_capture.py <ids or dirs>` records each scene on a headless Hyprland output at
the canvas's own size fitted in 1080p, 45 fps, x264 crf 18 (~50 MB a clip; `--crf 0 --max 3840x2160` for
lossless 4K at ~1 GB), and puts the compositor back afterwards;
`tools/we_compare.py <wallpaper> <clip>` renders our frames on a `g_Time` grid with WE's stock assets
(`WE_ASSETS`), aligns them to the clip, and writes per-tile PSNR, a map of tiles that animate in one
renderer and not the other, and the worst tiles side by side. Captures and reports live under
`papers/_we_captures/`. WE's `g_Time` starts ~40 ms before its first presented frame; what remains
of a match after that is the capture's own frame jitter. A capture must be silent: WE hears whatever
the machine plays, audio-reactive scripts scale layers by it, and we render as if in silence
(`we_capture_win.py` zeroes WE's `audioinputvolume` while recording; plan.md §4.34).

The two `#[ignore]`d tests in `render/capture.rs` need AppKit's real process main thread, which
`cargo test`'s harness never provides (it runs every test on a spawned worker), so
`cargo test -- --ignored` fails with "the renderer must be set up on the main thread" — that is
expected, not a regression. They cannot be un-ignored without a lib target to host a
`harness = false` integration test; they are verified manually.

## Design notes

`plan.md` is the living design document and the place decisions and open questions are recorded —
read the relevant section before reshaping a subsystem, and update it when a decision changes. Note
its goal has shifted: the deliverable is now playing a wallpaper live as the desktop background
(§14), with still-PNG export and the container/shader work as building blocks under it; exporting a
finished mp4 for some other app to play is superseded and dropped (§7, §8).

Commits are single-purpose with an imperative subject line and a body explaining *why*, including the
corpus evidence for a format decision. Work goes straight to `master`; this repo does not use feature
branches.
