# Wallpaper Engine → live desktop wallpaper app

**Goal.** Play a Wallpaper Engine wallpaper directly as the desktop
background — a live GL/video loop pinned behind the desktop icons, with a
Tauri front end to pick and tweak wallpapers, the way Wallpaper Engine itself
works (§14). Still-PNG export and the container/shader work under it remain
useful building blocks (thumbnails, debugging, Video-type passthrough) but are
no longer the deliverable; exporting a finished mp4 for some *other* wallpaper
app to play is superseded by that goal and dropped from the roadmap (§7, §8).

**Status** (2026-09-30). Container, type routing and the Video pipeline are
done. The Scene renderer draws every layer kind the library uses — images with
their own effect chains, puppets, particles on the GPU, text, composition and
solid layers, blend modes, bloom, camera zoom — and `simulate` plays it live,
running the scene's scripts and keyframe tracks every frame. Fidelity is
measured against native Wallpaper Engine run under Proton on this machine: 78
of the 87 library scenes are captured and scored (mean ~24 dB PSNR, range
6–51). What is still to build: the desktop backend on Linux (§14 — `desktop`
is macOS and Windows only, §4.54) and web wallpapers off Windows (§4.53). 60 fps (§14.7) is reached: 82 of 86
scenes at this panel's size, at or above native WE on the same Iris Xe.

**Start here** in a new session:

- §4.32 — the Proton reference captures: how to run WE and record it, the
  comparison tools, every fix they found with its measured effect, where the
  library sits, and the ranked open list. Read it before touching fidelity.
  §4.33 is camera parallax, measured on native WE on Windows; §4.34 text size,
  silent captures, and roll's direction; §4.35 camera shake; §4.36 alpha squared and frame 0;
  §4.37 ten user-reported scenes against Proton, with §15 the round planned after it.
- §14.7 — performance: the WE comparison on the same GPU, what each fix bought,
  and what is still open.
- `CLAUDE.md` — commands, the debugging hooks (`SIMULATE_DUMP`, `_LAYERS`,
  `_TRACE`, `_CLOCK`), format conventions that were each a real bug, and the
  measuring workflow.

---

## 1. What we already have

| Component | State |
|---|---|
| `.pkg` archive parsing + extraction | Done, verified byte-exact |
| `.tex` texture decode (RGBA8888 / RG88 / R8 / DXT1/3/5, LZ4, embedded PNG passthrough) | Done, verified pixel-identical against an independent implementation |
| CLI skeleton (`clap`), recursive discovery (`walkdir`) | Done |
| `project.json` parsing and type routing | Done, all six sample wallpapers route correctly |
| Video pipeline (still PNG + looping mp4) | Done, both sample video wallpapers export |
| Scene model (`scene.json` / model / material) | Done |
| Scene base composite (layers flattened to a still) | Done, both sample scenes match their previews |
| Shader preprocessor + shim (`#include`, combos, dialect rewrite) | Done, 28/28 corpus shaders compile |
| Headless GL renderer + effect chain | Done for one image layer + effects (§4); multi-layer/particle scenes fall back to the composite |

Crates in use: `anyhow`, `clap`, `ffmpeg-next`, `glow`, `glsl-include`,
`glutin`, `image`, `lz4_flex`, `objc2`/`objc2-app-kit`/`objc2-foundation`
(headless GL context on macOS), `png`, `raw-window-handle`, `regex`, `serde`,
`serde_json`, `texpresso`, `walkdir`.

---

## 2. Wallpaper taxonomy and routing

`project.json` carries a `type` field. It is the first thing the tool reads,
and it selects the entire downstream pipeline.

**Matching is case-insensitive.** Wallpaper Engine does not normalize what it
writes: the corpus contains both `"Scene"` and `"scene"`. Exact matching would
silently route half of it to the unknown branch.

| Type | Pipeline | Effort | Notes |
|---|---|---|---|
| `Video` | Passthrough — the mp4/webm is already inside the `.pkg` | Trivial | Extract, optionally transcode/resize. Biggest coverage-per-effort win. |
| `Scene` | Full shader renderer | Large | The core project. What our sample wallpaper is. |
| `Web` | Headless Chrome capture | Medium | Separate pipeline, shares the encode/loop stage. |
| `Application` | Unsupported | — | A Windows `.exe`. Detect and fail with a clear message. |

**Design consequence:** the type router is the top-level seam. Each pipeline
produces the same intermediate — a sequence of RGBA frames plus a frame rate —
and what consumes that (a still PNG, or the live desktop window, §14) is
shared by all three. Build the shared frame-source stage once.

---

## 3. Target module layout

```
src/
  main.rs            CLI, type routing
  reader.rs          (done) counting little-endian reader
  pkg.rs             (done) archive parse + extract
  tex.rs             (done) texture decode
  project.rs         project.json: type detection, title, metadata

  scene/
    model.rs         serde types for scene.json / effect.json / material.json
    resolve.rs       asset path resolution, dependency graph

  shader/
    preprocess.rs    #include resolution, COMBO defines, dialect rewrite
    shim.rs          our replacement for common*.h
    translate.rs     WE GLSL -> target dialect

  render/
    gpu.rs           wgpu device/queue setup, offscreen targets
    pass.rs          one effect pass (shader + textures + uniforms)
    chain.rs         the post-process chain over a base image
    capture.rs       GPU -> CPU frame readback

  web/
    server.rs        local static server for the unpacked wallpaper
    capture.rs       headless Chrome driving + frame capture

  export/
    still.rs         single-frame PNG
    loops.rs         loop period detection
    video.rs         ffmpeg encode
```

---

## 4. The Scene renderer

### 4.0 Scene geometry (settled while building the composite)

Two conventions had to be pinned down before anything could be placed, and
both are easy to get backwards:

- **Scene Y points up from the bottom edge.** Image rows go down, so the
  transform is `row = ortho.height - world_y`. Confirmed against the sample by
  where it puts the eyelash and hair layers of a portrait — the wrong sign puts
  them at the character's feet.
- **`camera.eye` is the editor's saved viewport, not the render view.** The
  visible rectangle is simply `(0,0)..(ortho.width, ortho.height)`. Both samples
  place their background layer at exactly the canvas centre with exactly the
  canvas extent, which only lines up under this reading; honouring `camera.eye`
  slides one of them half a screen off-centre.

An object's `origin` is its centre, `size` is its extent in scene units before
`scale`, and layer order is array order. Objects are distinguished by which of
`image`, `particle` and `sound` is present — there is no type tag.

### 4.1 Render model (established from the sample)

Scene wallpapers of the common kind are **one fullscreen image with a chain of
post-process passes**. No geometry, no 3D.

```
base image texture
   ↓
 effect[0] pass[0]  ── samples previous result as g_Texture0
   ↓                    plus its own mask textures as g_Texture1..3
 effect[1] pass[0]
   ↓
 effect[2] pass[0]
   ↓
final frame
```

Each pass ping-pongs between two offscreen render targets.

### 4.2 Parameter binding is data-driven

Every uniform in a WE shader carries a JSON comment naming its material key:

```
uniform float g_Amp;      // {"material":"strength","default":0.1,"range":[0.01,0.5]}
uniform vec2  g_Friction; // {"material":"friction","default":"1 1"}
```

`scene.json` supplies the values under `passes[].constantshadervalues`:

```
"constantshadervalues": { "strength": 0.1, "friction": "1 1", "speed": 1.0 }
```

So the binding table is **parsed out of the shader source itself**. No
per-effect special-casing, and defaults come from the same annotations when
`scene.json` omits a key. This is the single most important property of the
format for us — it means new effects mostly work without new code.

### 4.3 Textures per pass

`passes[].textures` is a positional array mapping to `g_Texture1`, `g_Texture2`,
… with `null` meaning "use the shader annotation's `default`" (e.g.
`util/noflow`, `util/black`). Those defaults are WE built-in utility textures we
will need to synthesise ourselves — they are small, constant, and describable
from their names (a flat 0.5/0.5 flow map, an all-black opacity mask, etc.).
`g_Texture0` is always the previous pass result.

### 4.4 Animation

All motion is a pure function of the `g_Time` uniform. There is no simulation
state. Frames are therefore **independently addressable** — render frame `n` at
`t = n / fps` — which makes the renderer stateless, trivially parallel, and
exactly reproducible. This is a large simplification and we should preserve it.
Confirmed in practice: re-rendering the same timestamp twice is byte-identical.

### 4.5 What building the chain actually settled

- **Vertex stage: option (b), always.** Every pass draws one fixed clip-space
  quad (`render/pass.rs::build_quad`) with `g_ModelViewProjectionMatrix` set to
  the identity, rather than running Wallpaper Engine's own vertex shader. It
  still expects that vertex shader's declared attributes/uniforms
  (`a_Position`, `a_TexCoord`, `g_TextureNResolution`) to exist and be fed, so
  its varyings come out identical to running the real thing — cheaper than
  option (a) without losing correctness, for the fullscreen case.
- **`g_TextureNResolution` is `(width, height, width, height)`.** Two shaders
  read it two different ways — `shake.vert` takes the ratio `.z/.x` (an
  atlas-packing remap, which is 1 when nothing is atlas-packed, as here) and
  `foliagesway.vert` takes `.z/.w` directly (the texture's real aspect ratio).
  Both are satisfied at once by setting all four components to the texture's
  actual pixel size.
- **A texture slot's combo switches on exactly when the slot is bound.** A
  sampler's own annotation can name a combo (`{"combo":"MASK"}`); it must read
  `1` exactly when `scene.json`'s positional `textures[]` actually names
  something for that slot, `0` otherwise — not from any value in `scene.json`
  itself, which never mentions combo names. (`shader::bind::texture_combos`.)
- **`textures[i]` binds `g_Texture{i+1}`; `g_Texture0` is always the running
  chain result**, never a positional entry — confirmed against
  `scene_example1`'s three effects, none of which puts a texture at index 0.
- **`util/noise` has no synthesized default yet**, unlike `util/noflow` and
  `util/black`; `foliagesway`'s noise-driven wobble falls back to flat black
  until one exists. Documented gap, not a silent one.
- **Compiling a chain is separate from redrawing it.** `scene::render::EffectChain`
  splits shader compilation, texture uploads and `scene.json` parsing (done
  once, in `prepare_effect_chain`) from the actual draw calls (`EffectChain::render`,
  called with a new `g_Time` every frame). One-shot export and the live
  simulator both build on this; only the simulator calls `render` more than
  once per chain.
- **Two different fullscreen quads, not one.** `build_quad`'s V mapping
  preserves texel row order (a pass with no displacement leaves the image
  alone), which is what lets any number of chained passes still agree with
  `read_rgba`'s row order with no flip needed there. `build_display_quad` is
  the one exception: going from that same row-preserving texture to an
  actual on-screen window needs exactly one flip, since GL always puts NDC's
  top edge at the window's top row — `blit_to_screen` uses this one, never
  `build_quad`. Mixing them up is exactly how the simulator first shipped
  upside down: the export path's `read_rgba` was quietly absorbing a flip
  that every pass introduced, and the direct-to-screen blit had nothing to
  absorb it. See `render/capture.rs`'s two `#[ignore]`d tests for the
  regression case (they need the AppKit main thread, which `cargo test`
  can't provide without a lib target — verified manually instead, by
  temporarily inlining them into `main()` and running via `cargo run`).

### 4.6 Live simulator

`wallpaper-engine simulate <wallpaper>` opens a real window (`winit` +
`glutin-winit`, GL 3.3 core same as the headless exporter) and redraws the
compiled chain every frame with `g_Time = start.elapsed()`, blitting the
result straight to the window instead of reading it back to the CPU. Only
`g_Time` is live; every other input Wallpaper Engine can feed a shader —
pointer position, system audio spectrum, time-of-day sync, now-playing
media — is not wired up (deliberately, for now: none of it is exercised by
this scene, and system audio loopback in particular is nontrivial on macOS,
needing a virtual device or a `ScreenCaptureKit` audio tap). A scene without
the one-image-plus-effects shape just shows the static composite in the
window rather than refusing to open one.

Resizing the window doesn't stretch the image to the new shape: `State`
records the scene's own pixel dimensions once at open time (every render
target matches it, chain or no chain), and `pass::blit_to_screen` letterboxes
— clears the whole window to black, then draws into a centered sub-viewport
scaled to fit while preserving that aspect ratio (`pass::letterbox`, unit
tested directly since it's pure arithmetic, no GL context needed).

An `egui` (`egui_glow`, winit-integrated) overlay draws an "Effect
Parameters" panel on top with one slider per range-annotated scalar `float`
uniform any pass declares (`scene::render::Tweakable`, `collect_tweakables`)
— e.g. `foliagesway`'s `g_Strength`, the wave-distortion knob that prompted
this. Each slider starts at the wallpaper's own preset (`scene.json`'s
`constantshadervalues`, not the shader's generic default — `scene_example1`
ships `strength: 0.65` for the sway and `0.1` for the shake, both above their
shaders' own `0.4`/no-op defaults) and its declared `range`; dragging one
feeds `EffectChain::render`'s `overrides` slice, which only overwrites that
one named uniform in the one pass it belongs to, leaving everything else —
including `export`, which always calls `render` with `overrides: &[]` — on
the wallpaper's own values. Discovery is fully generic (no per-effect
hardcoding): any current or future effect whose shader carries a `range`
annotation gets a slider for free.
`glow` is pinned to 0.17 rather than 0.18 specifically because that's what
`egui_glow` depends on and 0.x crates don't unify across minor versions —
confirmed a clean drop-in with no code changes elsewhere.

**Removed (2026-10-02).** The panel, `Tweakable` and the `overrides` slice are
gone, and `egui`/`egui_glow` with them: settings belong to the front end
(§14.1, §14.8), and the knobs WE itself shows a user are `project.json`'s
`general.properties`, which already reach the scene, not raw shader ranges.
A chain that reads no `g_Time` is now simply drawn once. `glow` stays at 0.17;
nothing forces it there any more.

### 4.7 Multi-layer scenes: what's still missing

`papers/scene_example2` is the concrete case (§13's "scope gap" scene): 12
objects — 9 image layers each with their own effect list (one carrying 13),
3 with keyframe animation, and 2 particle systems. Today's renderer shows the
static composite with every one of those listed as "not simulated." Four
separate gaps, not one:

- **Per-layer effect chains.** `effect_chain_shape` only fires for *exactly
  one* visible image layer, and even then `render_frame` flattens the whole
  scene to one canvas first and runs a single chain over that flattened
  image. Correct rendering is the other way round, per layer: render each
  image layer to its own texture, run *that layer's own* effect chain on it,
  then alpha-composite the processed layers together in order. `EffectChain`
  itself barely changes; the orchestration around it (currently
  `compose::render` once, then one chain) does.
- **Keyframe animation.** `Object::animationlayers` deserializes as opaque
  `Vec<Value>` today and is only checked for non-emptiness (to print the
  omission). Needs real types for keyframe tracks — which property (origin,
  scale, angle, alpha), timestamped values, an interpolation mode — evaluated
  at the render timestamp and fed into that layer's transform.
- **Particle systems.** `Object::particle` names a preset path that is never
  read. A new subsystem: parse the preset (emitter shape/rate, particle
  lifetime, per-particle velocity/size/color, the material it draws with),
  simulate particle state as a function of time, render instanced sprites at
  the right z-order. Not a generalization of existing code — nothing to
  extend.
- **Blend modes.** `MaterialPass::blending` is parsed but never read;
  `compose::render` always does plain "over" blending via `imageops::overlay`.
  Particles in particular are almost always additive, so this has to land
  before particles look right, not after.

(Layer rotation — `angles` — is also an already-documented composite gap in
the same code path, but doesn't come up in `scene_example2` specifically.)

This is comparable in size to §4's original effect-chain build, and is a
different fork of work than the desktop backend (§14) — the backend generalizes
*where* the chain's output goes (a real desktop window instead of one still);
this generalizes what the chain covers in the first place, for any wallpaper
the backend then plays. Tracked as its own phase, §11.

### 4.8 Composition layers — the gap `scene_example3`/`4` exposed

Two more corpus scenes (`papers/scene_example3` "Hope", `scene_example4` "Into
the night") turned up three format shapes the loader had never seen, each of
which failed the *whole* wallpaper rather than one layer. All three are now
parsed; only the last is a missing feature rather than a missing field.

- **User-property bindings.** Any value in `scene.json` may be bound to a
  wallpaper setting and is then written as `{"user": "moon", "value": true}` in
  place of the bare value — or `{"user": {"name": "clock", "condition": "1"},
  "value": false}` when a layer belongs to one setting of a combo. It reaches
  keys no struct models (`pointsize`, `text.scriptproperties.use24hFormat`,
  individual `constantshadervalues` entries), so `model::parse_scene` strips the
  wrapper document-wide before serde sees it. We keep `value`, the published
  default; the user's *own* setting lives in `project.json`'s
  `general.properties`, which `scene/` deliberately never opens. Across the
  corpus the two agree except `scene_example4`'s cloud opacity (0.3 vs 0.2), so
  wiring the two together is a real but small future decision — it would also
  give the simulator a Properties panel matching WE's own.
- **`colorrandom` with no `max`.** Half the corpus's colour initializers write
  only `min`; the absent half means "same as `min`", not zero. Reading it as
  zero would have turned those particles black — but in practice it failed the
  parse, and with it every particle system in both scenes.
- **Effect passes that are commands.** `motionblur`'s middle pass is
  `{"command":"copy"}` between two persistent `_rt_FullCompoBuffer` targets, and
  carries no `material`. The buffers it ping-pongs are *frame history*, kept
  since §4.43. An effect with any other command than that and `swap` (§4.48) is still skipped with a
  note instead of being run half-wired — the rest of the layer's chain runs.

The feature gap underneath: **composition and post-processing layers**. WE's
"Composition Layer" and "Post-Processing Layer" are image layers whose model is
`models/util/composelayer.json` / `fullscreenlayer.json` — files that ship with
the *program*, not the wallpaper, exactly like `common.h` and `util/white`.
They carry no art. Their effect chain runs over **whatever is composited beneath
them**, and the result replaces that region. `render_frame` and the simulator
both run each chain over its own layer's texture only, so there is nothing to
feed them; today they are skipped with an omission naming what was lost. That is
six of `scene_example4`'s ten image layers (its blur, shine and cloud passes)
and two of `scene_example3`'s, so both scenes render their art correctly but
flat.

Implementing it is a change to the compositor, not to `EffectChain`: composite
in scene order into an accumulation target, and when a composition layer comes
up, bind that accumulation as the chain's base (`PassTexture::LayerBase`
already exists for exactly this shape, since `*_combine` passes bind
`_rt_imageLayerComposite_*`), run the chain, and continue compositing from its
output. The layer's own `origin`/`size`/`scale` bound the region;
`fullscreenlayer` is the whole canvas.

### 4.9 Cross-reference against Wallpaper Engine's own asset tree

A copy of WE's `assets/` (its `shaders/`, `materials/util/`, `models/util/`,
`effects/`, `particles/`, `presets/`) was read once as a reference. Nothing from
it is copied into this repository — §5.2 still stands, the shim stays our own
work, and `--we-assets` stays the way to run against the real thing. What the
read settles is *which of our guesses are wrong*, in priority order.

**Wrong output in wallpapers we already render:**

- **`ApplyBlending`'s mode numbering is not ours.** WE dispatches on the
  `BLENDMODE` *macro* (its `blendMode` argument is ignored) over 32 modes:
  1 darken, 2 multiply, 3 colorburn, 4 subtract, 5 `min`, 6 lighten, 7 screen,
  8 colordodge, 9 add, 10 `max`, 11 overlay, 12 softlight, 13 hardlight,
  14 vividlight, 15 linearlight, 16 pinlight, 17 hardmix, 18 difference,
  19 exclusion, 20 subtract, 21 reflect, 22 glow, 23 phoenix, 24 average,
  25 negation, 26 hue, 27 saturation, 28 color, 29 luminosity, 30 tint,
  31 `A + B·opacity`, 32 `mix(A, A + A·B, opacity)`, anything else normal. Our
  `common_blending.glsl` invented an 8-mode table (1 add, 2 multiply, 3 screen,
  …), so *every* mode above 7 falls through to normal — a plain replace. Eight
  call sites in the corpus: `shine_combine`, `godrays_combine` and `pulse`
  default to 9 (add), `lightshafts` (in `scene_example1`, which we treat as
  correct today) to 31, `caustics` to 32. Those combine passes are currently
  overwriting the layer where they should be adding to it.
- **`TEXnFORMAT` is never defined.** `common_fragment.h` declares
  `FORMAT_RGBA8888 0 … FORMAT_BC7 12` and WE injects `TEX0FORMAT`/`TEX1FORMAT`/
  `TEX2FORMAT` per bound texture. Our `common_fragment.glsl` is empty, so
  `#if TEX2FORMAT == FORMAT_R8` in `lightshafts.frag` compares 0 to 0 and takes
  the single-channel branch for an RGBA texture. `tex.rs` already parses the
  format out of the `.tex` header, so the values are in hand at bind time.
- **`blur7a` is a different kernel.** WE's is an asymmetric four-tap
  (offsets +2.352, +0.469, −1.409, −3.0; weights .2028/.4045/.3214/.0713), not
  the symmetric five-tap we wrote. `blur13a`'s offsets and weights are close but
  not equal; `blur3a` matches exactly. Four call sites.
- **Effect FBO scales are ignored.** An effect's `fbos` block declares
  intermediate targets with a `scale` divisor — `blur` works at scale 4,
  `godrays` and `shine` at 2 — and `prepare_effect_chain` allocates every target
  at full layer size. The blur radius is in texels of its target, so ours comes
  out several times weaker than WE's, at several times the cost.
- **`squareToQuad` has no degenerate branch.** WE falls back to an affine map
  when `det == 0`; ours divides by it.

**Missing pieces of the shim** (nothing in the corpus calls them yet, so they
fail only on the next wallpaper): `common.h`'s `hsv2rgb`, `rgb2hsv`,
`greyscale`, `M_PI_HALF`, `SQRT_2`, `SQRT_3`; all of `common_fragment.h`'s
`DecompressNormal`, `ComputeLight*`, `ConvertTexture0Format`, `ConvertSampleR8`
(10, 5 and 1 uses across WE's own shaders); and the seven headers we have no
shim for at all (`common_composite`, `common_fog`, `common_foliage`,
`common_particles`, `common_pbr`, `common_pbr_2`, `common_vertex`).
Confirmed correct as written: `rotateVec2` (identical), `M_PI`/`M_PI_2` (note
`M_PI_2` is 2π, not π/2), `blur3a`, `squareToQuad`'s main branch, and the whole
HLSL-alias approach — WE ships no GLSL alias header, so those macros do come
from its compiler and writing our own was the only option.

**Structural gaps the assets make concrete:**

- **`bind` is the authority for pass inputs, and `previous` means the effect's
  input image — not the previous pass.** Every definition pass carries
  `bind: [{"name": "previous" | "_rt_<fbo>", "index": n}]` (43 of 83 passes in
  the 46-effect library). `godrays`/`shine` bind their half-res rays at index 0
  and `previous` at index 1; `blur` binds `previous` at index 2. Our
  "slot 0 is always the previous pass, everything else from scene.json" model
  gets the same answer for linear chains and for the three combine passes we
  special-cased, and would get the wrong one for anything else.
- **Composition layers** resolve exactly as §4.8 guessed:
  `models/util/composelayer.json` → `materials/util/composelayer.json` →
  shader `composelayer` with `textures: ["_rt_FullFrameBuffer"]` and
  `passthrough: true`; `composelayer.vert` draws a quad in texture space while
  carrying the layer's MVP-transformed position through as `v_ScreenCoord`, and
  the fragment samples the frame buffer at `screenCoord/w · 0.5 + 0.5` — i.e.
  the layer's image *is* the frame so far, cropped to the layer's on-screen
  rect. `fullscreenlayer` is the same with the `passthrough` shader and the
  whole canvas. There is also `solidlayer` (shader `flat`), `projectlayer` and
  `composelayer_depthtest`, and a `CLEARALPHA` variant.
- **Layer-level blend modes go through the same 32-mode table.**
  `genericimage2.frag` binds `g_Texture4 = _rt_FullFrameBuffer` under
  `#if BLENDMODE` and blends the layer against the frame in-shader. That is
  `scene.json`'s `colorBlendMode`, which we do not parse — it is 0 on all 22
  corpus objects, so nothing is wrong yet, but it is not the material's
  `translucent`/`additive` (that one is GL blend state) and needs the frame
  buffer bound to work at all.
- **Particle vocabulary is about half implemented.** Across WE's ~250 presets:
  emitters `sphererandom`/`boxrandom` — both done. Initializers missing
  `rotationrandom` (93 uses), `angularvelocityrandom` (45),
  `mapsequencebetweencontrolpoints`, `mapsequencearoundcontrolpoint`,
  `positionoffsetrandom`, `remapinitialvalue`, `hsvcolorrandom`. Operators
  missing `angularmovement` (45), `colorchange` (30), `remapvalue`,
  `alphachange`, `reducemovementnearcontrolpoint`, `vortex`(+`_v2`),
  `maintaindistance*`, `boids`, `capvelocity`. Renderers missing `rope` (24)
  and `ropetrail` (17). These are exactly the "rendered without an
  initializer / without a renderer" notes `scene_example3`/`4` print.
- **`.tex` formats.** WE's format enum runs to `FORMAT_BC7 12` and includes
  RGB888, RGB565, ETC1/ETC2, RG1616F and R16F; `tex.rs` handles RGBA8888,
  DXT1/3/5, RG88 and R8. BC7 is the likely one to hit.
- **WE's JSON parser is lenient.** Its own
  `effects/fluidsimulation/effect.json` has a trailing comma, which
  `serde_json` rejects — and a wallpaper using that effect ships a copy of it.
- **Builtin textures exist as real files**: `materials/util/` has `white`,
  `black`, `noflow`, `noise`, `clouds_256`, `perlin_256`, `uniform_256`,
  `flatnormal`, `fur`. We synthesize the first four and stand in for the noise
  ones; the synthesized noise is not WE's, so any effect sampling it differs.
- **Not modelled at all**: text/clock layers (`text`, `font`, `pointsize`,
  `horizontalalign`, … — the clock in both new scenes), `parallaxDepth`
  (nonzero on 16 corpus objects; WE moves layers with the cursor), and the
  `assets/scripts/` JS binding that drives user-property scripts.

**Landed from this pass** (all of it our own code; nothing of theirs shipped):

- the 32-mode blend table, the exact blur kernels (`blur3a`/`7a`/`13a` plus the
  radial trio), `hsv2rgb`/`rgb2hsv`/`greyscale`/`M_PI_HALF`/`SQRT_2`/`SQRT_3`,
  `squareToQuad`'s affine branch, and `common_fragment`'s `FORMAT_*` table with
  `TEXnFORMAT` defaulting to RGBA;
- `preprocess` no longer hands a shader a zero-valued stand-in for a name the
  shim defines — that was what made `#if TEX2FORMAT == FORMAT_R8` true for every
  texture;
- effect `fbos`/`target`/`bind`: passes render at their declared scale (blur at
  4, godrays and shine at 2) and take their inputs from the `bind` list;
- composition and post-processing layers, in the live simulator: the frame is
  lifted out of the composite by `pass::copy_region` into a rect-sized target,
  fed to the layer's chain as its base, and drawn back over the same rectangle.
  The rectangle is clipped to the canvas — `scene_example4`'s cloud layer is
  3.07x the canvas in Y, and only the part over the canvas has a frame under it.
  `export` still lists them as omissions: that path only has the frame as CPU
  pixels after the flatten.

Two more gaps surfaced while doing it, both fixed:

- **`scene.json` sets combos per pass.** An effect pass carries a `combos` map
  next to `constantshadervalues`, and it is how a separable blur's second pass
  is told to run vertically — `godrays`, `shine` and `blurprecise` all write
  `{"VERTICAL": 1}`. Ignoring it meant both halves of every gaussian blurred the
  same axis.
- **The two stages disagree about a uniform's type.** WE's own `clouds`
  declares `g_CloudSpeeds` as `vec2` in the vertex shader and `vec4` in the
  fragment. Only one survives linking, and uploading the other width is an
  `INVALID_OPERATION` that kills the draw — which is why that layer failed the
  moment composition layers started running it. `pass::Program` now reads the
  active uniform widths back from the linked program and skips any value that
  does not match.

**The shim is now verified against the real headers, symbol by symbol.** Every
function and macro Wallpaper Engine's five wallpaper-facing headers export was
diffed against ours by name and arity: **zero mismatches**, and the only names
we do not carry are `inverse(mat3)` (WE declares it only under `#if HLSL`;
GLSL 330 has it built in) and the `ComputeLight*` / `ComputeMaterialSpecular*`
family, which only WE's own model shaders call and no wallpaper packages. Ours
additionally carries the HLSL aliases (`mul`, `saturate`, `CAST*`,
`texSample2D`, …) that WE injects from its compiler rather than a header, and
the `TEXnFORMAT` fallbacks. Those five are the complete surface: across all
eight scene wallpapers, packaged shaders include *only* `common.h`,
`common_blending.h`, `common_perspective.h`, `common_blur.h` and
`common_fragment.h` — the other seven headers belong to engine shaders that
never ship inside a wallpaper.

That matters because it settles attribution. With the headers proven
equivalent, a shader that still fails is failing on our own code or on its own
source, and the split turned out to be:

- **Ours, now fixed.** A `varying` the two stages declare with *different types*
  — `scene_example6`'s `color_grading` says `vec4` in the vertex stage and
  `vec2` in the fragment. GLSL 1.20's `varying` was matched loosely enough to
  survive that; rewritten to 330's `in`/`out` the linker rejects it. The
  fragment's declaration now takes the vertex's type and the body reads it
  through a `#define` restoring the width it expected (`preprocess::
  reconcile_varyings`). Five of that scene's six chains were failing on it.
  Also **unbalanced conditionals**: `scene_example5`'s `iris_movement__.vert`
  carries one `#endif` too many, which WE consumes because it resolves `#if`
  itself and we do not (§6). `balance_conditionals` drops directives with
  nothing open and closes what is left open.
- **Theirs, not fixable without an HLSL front end.** Every remaining failure —
  nine chains across `scene_example5`/`7`/`8`, all third-party Workshop shaders —
  is a construct only HLSL accepts: brace array initialisers
  (`const vec2 kernel[16] = { … }`), implicit `float`→`int` in an initialiser
  (`for (int i = u_MinFreqRange; …)`), implicit `bool`→`float`
  (`depth *= (depth < limit) * 6.0`), implicit vector truncation
  (`vec2 da = someVec4 * someVec2`), argument-order scalar promotion
  (`max(0, someVec3)`), and `%` on floats. Wallpaper Engine compiles these as
  HLSL on Windows; its own GL backend would reject them the same way we do.
  The layer still renders, minus that one effect.

**Decision this forces.** §5.2 chose a shim written from measured usage because
the headers are not ours to ship. That still holds for their *source*, but the
mode numbering above is an interop fact and the blend formulas are standard
compositing math we can write ourselves; matching them is a rewrite of our own
header, not a copy. The alternative — keep the shim approximate and treat
`--we-assets` as the accurate path — is only defensible if the accurate path is
reachable at render time, which today it is not: `--we-assets` exists on the
`shaders` subcommand alone. Wiring it into `simulate` and `export` would also
make the shim's error measurable (dump the same frame both ways, PSNR the
difference), which is what §12 asks for.

### 4.10 Particle sprites — settled against real Wallpaper Engine output

The Windows peer session captured a real WE desktop at 1920x1080 for
`scene_example6` and `scene_example8`, which is the first behavioural ground
truth this project has had (`preview.gif` is a 160x160 centre crop and is
useless for comparison). Two things fell out of it.

**Object parenting was missing entirely.** A scene is a tree: `origin`, `scale`
and `angles` on a child are relative to its parent. `scene_example6` parents 31
of its 59 objects, and read absolutely its umbrella sits at knee height rather
than over the character's head. Fixed in `compose::resolve_anchors`; the other
seven corpus scenes have no parenting and re-render bit-identically.

**Every particle was drawn as a bright radial gradient**, which cost a 31%
whole-frame brightness error. Measuring the real sprites shows they fall into
two classes, and conflating them is the bug:

| sprite | mean alpha | mean RGB |
|---|---:|---:|
| `particle/halo` | 0.152 | 1.000 |
| `particle/halo_4` | 0.040 | 1.000 |
| `particle/fog/fog1` | 1.000 | 0.052 |
| `particle/nature/rain1` | 1.000 | 0.006 |

The second class is alpha-*opaque* with the picture in RGB, drawn additively,
where black contributes nothing — `nature/rain1` is 99.4% black with a few
bright streaks, and `scene_example6` draws 64 of them at 800–1600 scene units
each. A tinted gradient in its place adds roughly thirty times the light it
should, which is exactly the fog that blanketed our canvas.

**Decision.** These are engine assets, so §5.2 applies: not ours to ship, and
downloading a copy from elsewhere does not change that. Instead
`tools/make_sprites.py` *draws* eleven stand-ins and calibrates each one's mean
to the measured table above; they are checked in under `src/scene/sprites/` and
`include_bytes!`d (about 48 KB). Energy is matched by construction, shape only
approximately — which is the right trade, because energy was the systematic
error and shape is what a Perlin cloud gets close enough on. `sprite::resolve`
still prefers a real texture: package first (workshop sprites live there), then
an install if one is pointed at, then the stand-in. The tests re-measure the
checked-in PNGs, so the calibration cannot drift silently.

### 4.11 `colorBlendMode` — the layer's blend against the frame

`scene.json`'s `colorBlendMode` picks a Photoshop-style blend of a layer against
everything under it, in `weBlendColor`'s numbering. It is **not** the material's
`translucent`/`additive`, which is GL blend state; this one needs the
destination readable in the shader, so `composite_layer_blended` copies the
frame's rectangle out with `copy_region` and blends against it, taking the
fixed-function path at mode 0.

§4.9 recorded this as harmless because it was 0 on all 22 objects then in view.
Across the whole corpus it is 0 on 179 of 183 — but the four exceptions are all
in `scene_example8`, at modes 1 (darken), 4 (linear burn), 11 (overlay) and 12
(soft light). Two are its cloud layers, and all four *darken*: compositing them
plain-over pasted the clouds onto the sky as bright white slabs. Honouring the
mode is worth **+3.4 dB** on that scene by itself. The other two are text layers,
which nothing renders yet.

### 4.12 Measured against real Wallpaper Engine

Seven captures, one per corpus scene bar `Magic-Hat` (not a Workshop item).
Whole-frame PSNR against the capture, and mean luminance beside the reference's:

| scene | PSNR before | PSNR now | luminance | reference |
|---|---:|---:|---:|---:|
| ex1 ATRI | 28.62 | 28.62 | 178.0 | 179.0 |
| ex2 Dusk Town | 28.28 | 28.28 | 149.6 | 149.7 |
| ex3 Hope | 17.84 | 17.87 | 131.6 | 131.0 |
| ex4 Into the night | 25.21 | 25.68 | 68.0 | 69.0 |
| ex5 听星·伊蕾娜 | 21.58 | 21.35 | 89.7 | 89.5 |
| ex6 Rainy Day | 12.99 | 18.52 | 56.4 | 55.6 |
| ex8 Matte Clouds | 14.17 | 22.94 | 86.7 | 81.3 |

Caveats that decide which numbers are trustworthy, all from the install's
`config.json`: ex2/3/4/5 had **no** saved property overrides, so they render at
stock defaults and their numbers are clean. ex6's reference has "Screen water
flow" and "Screen raindrops" switched on when both default to off, so part of
its residual gap is a different picture rather than a worse one. ex1's has
`rate: 200`, which scales animation speed, so its timing cannot match. ex8 is
the single most trustworthy target — no overrides, no audio-reactive layers.

ex5's 0.23 dB dip is particle *phase*: our RNG places its stars differently from
WE's, and two previously-dropped chains now contribute. Its luminance moved
closer to the reference over the same change.

### 4.13 Scene bloom and HDR — what `scene_example8`'s sunset was missing

`general.bloom` is a post-process over the finished frame that nothing here ran.
It is not a garnish: ex8 is a sunset whose sun is a large saturated glow that
exists *only* because of it, and without it the horizon renders ~30% dim and the
sun reads as a few lit cloud edges. `render/bloom.rs` implements it — the
extract and the combine verbatim from `downsample_quarter_bloom.frag` and
`combine.frag`, the blur as a mip chain because that is what `bloomhdriterations`
and `bloomhdrscatter` describe.

Two things had to land with it:

- **`general.hdr` means floating-point targets** (`pass::Format`). A bloom
  threshold is meaningless if nothing can exceed it, and in an 8-bit target the
  sun clamps to 1.0 alongside the rest of the sky, so a 0.65 threshold extracts
  almost nothing. Worth 0.46 dB on ex8 by itself.
- **An HDR scene tunes `bloomhdr*` and leaves the plain pair at defaults.** ex8
  writes 0.12/0.55/0.67 for HDR and stock 2.0/0.65 for the other, so reading the
  wrong pair drives the bloom sixteen times too hard.

Also found while chasing the sun: `g_PointerPosition` is declared by the shaders
that use it, never by a header, so nothing bound it and GL left it at (0, 0) —
the corner. Anything positioned by the cursor was a full screen out. It is bound
to the centre until a real pointer is tracked (§14).

### 4.14 Two particle bugs the per-layer profile found

After the bloom landed, ex8 was still 19% *dim* overall, and the deficit grew
with brightness — which reads like a tone curve and is not one. A gamma of ~0.8
recovered 1.4 dB, but 0.8 is no colour-space exponent and the sRGB encode
(0.4545) made it markedly worse, so the "wrong colour space" explanation was
dead. Rather than fit a curve, the thing to do was ask *which layer* darkens the
frame: compositing the stack one layer at a time and measuring gives that
directly.

The answer was stark. **MAIN alone** — the base image and its own chain — comes
out at luminance 79.8 against the capture's 81.3, with the sun at 165 against
157. It was already right. Adding the twenty fog and smoke systems above it
dropped the frame to 58.6. The particles were *subtracting* light.

Two distinct causes, both now fixed:

- **Single-channel sprites are coverage masks, not grey images.** WE stores
  `particle/fog/fog1` and `particle/nature/rain1` as `R8`, and
  `particle/misc/wave` as `RG88` with an unused second channel; `tex.rs` expands
  those to opaque grey, which is right for dumping a viewable PNG and wrong for a
  sprite. Drawn by a `translucent` system, an opaque near-black fog puff *paints*
  near-black. `sprite.rs` now remaps any sprite that is opaque everywhere to
  white-over-luminance-coverage. Note this is provably a no-op for *additive*
  systems — premultiplied, `rgb 0.05 × a 1.0` and `rgb 1.0 × a 0.05` are the same
  colour — which is why it moved ex8 and left ex3–ex6 alone.
- **`REFRACT` particles multiply the frame; they do not cover it.**
  `genericparticle.frag` under `#if REFRACT` binds `_rt_FullFrameBuffer` and ends
  `color.rgb *= texSample2D(g_Texture3, refractTexCoord).rgb`. A white sprite over
  a dark sky therefore *disappears* — which is why `wet_snow1` is invisible in
  Wallpaper Engine and was a field of white discs here. The compositor already
  had the machinery from §4.11: multiplying the layer in is `mix(dst, dst·src,
  src.a)`, blend mode 2, and reproduces it exactly bar the screen-space offset
  the normal map adds. Nine of `scene_example6`'s particle materials declare
  `REFRACT`, one of `scene_example4`'s, three of `scene_example8`'s.

Together these are worth **+4.1 dB** on ex8, +0.8 on ex6 and +0.5 on ex4, and
they also confirmed the bloom parameters: with the frame's brightness correct,
the scene's own `bloomhdrstrength` of 0.12 is the clear optimum and anything
stronger is monotonically worse. The earlier sweep that preferred 4.0 was
compensating for the mask bug.

### 4.15 Rotation, text layers, and the noise floor

**Roll.** `angles.z` is applied by the compositor: the layer's quad places itself
from `u_Rect` rather than from the viewport, so it can turn about its own centre
and reach outside its rect. At zero roll it reproduces the old viewport
placement exactly, which `scene_example1` and `scene_example2` — neither of
which rotates anything — confirm by re-rendering bit-identically.

Particle layers are the exception and take their roll in `particle::Placement`
instead. Their raster is the whole canvas, so rolling the quad would swing the
entire field about the canvas centre rather than about the emitter. Most of the
corpus's rotation is on particles: 31 systems in `scene_example8`, 16 in
`scene_example6`, against five image layers between them.

**Text layers.** An object with a `text` field is a text layer, rendered to a
raster the ordinary image path then carries. Two things about the format
dominate the implementation:

- *The text is usually a script*, and it is now run — see §4.21. It arrives as
  `{"script", "scriptproperties", "value"}`, where `value` is only the
  design-time preview: sometimes a real string frozen at publication
  (`"PM O8:24\nApr. 14 2025"`, `"12:34"`), sometimes a bare placeholder
  (`"<Date>"`) that was never drawable. A placeholder is still not drawn when the
  script cannot run — putting the literal text `<Date>` on a wallpaper is worse
  than leaving the layer out — and the omission says which.
- *The font usually is not ours.* Exactly one font in the corpus ships inside a
  package; the rest name a Wallpaper Engine asset or a system family. The search
  is package, then an install, then the system's own fonts by family, so a
  missing engine font degrades to a similar face instead of dropping the layer.

Glyph size is **fitted to the box**, not taken from `pointsize`. The two do not
agree: `scene_example8`'s clock box is exactly two 32pt lines tall while its
watermark box is eight times that, and WE draws the watermark filling it. Fitting
reproduces both without a magic constant. *(Superseded 2026-11-29 by §4.32 open
item 3: a native 4K capture showed WE sizes glyphs from `pointsize`, and the
watermark's box is simply two such lines plus padding.)*

**Alpha keyframe tracks**, because text needs them: `scene_example8`'s intro
watermark fades 1 → 0 over its first seven seconds, and frozen at its published
1.0 it would sit on the wallpaper forever. `hoist_alpha_tracks` copies the track
somewhere `strip_driven_values` will not flatten it — every control point carries
`frame`, which is itself a driver key — and the compositor multiplies the layer's
baked alpha by the sampled ratio.

**A note on the metric.** Rendering `scene_example8` at t=2.6, t=10 and t=60 and
scoring each against the capture taken at that same moment gives 21.7, 20.5 and
22.4 dB — for one unchanged renderer. The scene is animated and our particles do
not track WE's frame for frame, so whole-frame PSNR here carries a noise floor
of roughly ±1.5 dB. Differences smaller than that are not evidence. The findings
in §4.11–4.14 were worth acting on because they were *multiple* dB and because
each had a mechanism behind it; the last few tenths are not worth chasing with
this metric, and a region crop or a structural check is the better tool at that
scale.

**What is left on ex8.** Luminance is 87 against 83 — a few percent over, from
the wrong side now. Camera zoom (1.03) and camera shake are both on in the
wallpaper's own settings and neither is implemented, which offsets every pixel in
the frame. The sprites remain plausible rather than identical: a Perlin cloud is
not WE's cloud.

### 4.16 Where the live frame time actually goes

The live simulator runs the corpus's heavy scenes at 9–17 fps where Wallpaper
Engine runs them at 60, and the gap is entirely CPU: `scene_example3` settles at
66 ms of CPU a frame against 4 ms of upload and 0 ms of GPU, `scene_example6` at
~105 ms, `scene_example8` at ~40 ms.

The obvious suspect is wrong, and it is worth writing down so it is not
re-suspected. Particles are re-integrated from birth every frame — the stateless
design that makes any `g_Time` independently addressable — and the per-frame cost
visibly climbs (10 ms → 66 ms over `scene_example3`'s first few seconds), which
looks exactly like an integration cost growing with particle age. It is not.
Measured by disabling the particle raster and leaving everything else running:

| `scene_example3` | CPU/frame |
|---|---|
| full | 66 ms |
| particle raster disabled, integrating from birth | 9 ms |
| particle raster disabled, one incremental step per particle | 9 ms |

Integration is free — 1600 particles × up to 90 steps is a few hundred thousand
float operations spread across every core by `rayon`. The climb is the particle
*population* filling to `maxcount`, and the cost is tiny-skia filling sprite
rects. It is pixel-bound, not particle-bound: dropping `particle_sim_scale` from
0.28 to 0.2 (a 0.51× area) takes 65 ms to 33 ms, and turning off anti-aliasing
and dropping to nearest-neighbour sampling change nothing at all.

So an incremental live particle state — keeping each slot's `Motion` and
advancing it by one frame — buys nothing, and was reverted after being measured.
The fix is to stop rasterizing particles on the CPU: draw them as instanced
quads through the GL context that is already open, which removes the fill *and*
the 4–19 ms per frame spent uploading the finished raster back to the GPU.

### 4.17 Particles on the GPU — what it cost and what it bought

Done (`render/particles.rs`). Simulation now stops at a `particle::DrawList`;
what turns that into pixels is the caller's, so the same simulation feeds the
instanced GL pass and tiny-skia both. The CPU raster survives as the still
exporter's path and as the live fallback for a particle layer carrying effects
— no corpus particle object has any, all 41 across eight scenes declare zero.

| live, at `g_Time` 6 s | before | after |
|---|---|---|
| `scene_example3` | 15 fps (cpu 66, upload 4, gpu 0 ms) | **120 fps** (cpu 0, upload 0, gpu 1 ms) |
| `scene_example6` | 10 fps (cpu 95, upload 15, gpu 2 ms) | **50 fps** (cpu 15, upload 4, gpu 3 ms) |
| `scene_example8` | 15 fps (cpu 43, upload 19, gpu 5 ms) | 15 fps (cpu 1, upload 0, gpu 50 ms) |

Verified as a number, not an impression: forcing the CPU path at full
resolution and diffing the composited frame puts the instanced pass at 51.2 dB
PSNR on `scene_example3` and 47.5 dB on `scene_example6`. Against the
*unmodified* pre-change baseline `scene_example3` is 65.8 dB — the remaining
gap on the other two is resolution, not rasterization, because the CPU path had
to shrink its canvas and this one does not.

Three things were only learnt by measuring:

- **The per-layer composite was the cost, not the fill.** The obvious shape —
  each system into its own scratch target, then composite — made
  `scene_example8` *worse* than the CPU path (11 fps, 88 ms of GPU). Dropping
  the scratch to 0.35× the canvas moved it by 5 ms, which is what proved the
  fill was never the problem: 35 canvas-sized composites were. Drawing
  straight onto the frame instead removed both the clear and the composite and
  took it to 50 ms. A system only needs a layer of its own when it mixes
  `additive` and `translucent` presets, or its layer carries a
  `colorBlendMode` or an alpha track; otherwise summing into a transparent
  layer and adding that layer is the same arithmetic as adding each particle,
  and alpha-over is associative.
- **Premultiplied alpha is what makes the blends match.** GL's fixed-function
  blending reproduces tiny-skia's `Plus`/`SourceOver` exactly on premultiplied
  source and cannot on straight. So the particle pass writes premultiplied and
  `composite_layer_blended` takes a flag, rather than the pass paying a
  full-canvas unpremultiply the compositor would only undo. The flag matters
  for exactly one thing: the blend-mode arms are written against straight
  alpha, which is the path `scene_example8`'s refracting wet snow takes.
- **`glDrawArraysInstancedBaseInstance` is GL 4.2 and macOS stops at 4.1.**
  Each batch re-points its four instance attributes at its own slice instead.

`scene_example8` is unchanged in frame rate but draws its particles at the full
4K canvas instead of 0.24× of it, and is visibly closer to its own
`preview.gif` for it — the upscale was smearing fog across the whole frame.
Its remaining 50 ms is real overdraw: 35 fog and smoke systems whose sprites
each cover most of a 4K canvas. The next move for it is one of

- merge a *run* of consecutive particle layers into one reduced-resolution
  scratch composited once — `scene_example8`'s 41 particle objects fall into
  runs of 29, 1, 6 and 4, so the big run would collapse to a single composite
  and could then afford to be drawn at half resolution;
- or render the whole scene at display resolution rather than at the authored
  canvas resolution, which is what Wallpaper Engine itself does and would help
  every layer, not just particles.

### 4.18 Render resolution is the next lever, and it is the *chains* that matter

**Built** (§4.23 is what it cost). The measurements below are what motivated it
and they reproduce exactly; the attempt described at the end of the section is
not the one that landed.

`scene_example8` is not particle-bound and never was after §4.17. Ablations,
all at `g_Time` 6 s:

| `scene_example8` | GPU/frame |
|---|---|
| full | 46 ms |
| particle pass disabled entirely | 41 ms |
| particle coverage shrunk 4x | 45 ms |

So the whole particle pass is 5 ms of 46, and its *fill* is nearly free. Its
batching is already tight as well: 1343 instances in 37 draw calls across 40
systems, so draw-call count is not it either.

What is left is resolution — but only if the **layer images** scale with it.
This distinction cost a wrong conclusion and is the point of writing it down.
Scaling the composite target and every layer rect while leaving each layer's
own image at canvas size leaves every effect chain running at 4K, because a
chain's passes are sized from the image it was compiled against:

| `scene_example8` render scale | composite + rects only | + layer images |
|---|---|---|
| 1.0 | 44 ms | 45 ms |
| 0.667 | 39 ms | **21 ms** |
| 0.5 | 37 ms | **11 ms** |

Quartering the pixel count is worth 16% if the chains stay at 4K and **4x** if
they do not — 20 fps to 66. The chains are the cost, and they are only reachable
through the image handed to `prepare_effect_chain`.

This is also what Wallpaper Engine does. Captures from a real install on a
1080p machine come back 1920x1080 for `scene_example8`, whose authored canvas
is 3840x2160 — it renders at the display, not at the canvas, and 0.5 is exactly
the scale that gives us 66 fps.

**The attempt that was abandoned, kept because its failure is the instructive
part.** A `render_scale` taken once from
`window.current_monitor()` (capped at 1.0 and at the canvas), layer images
resized to it before upload and chain compile, every rect, particle placement,
composite and bloom target in render pixels — all inside `simulate.rs`, no
`compose.rs` change needed. It compiles clean, keeps all 171 tests, and leaves
`scene_example3` untouched at 120 fps because its canvas is already 1080p so
the scale is exactly 1.0.

It renders wrong. `scene_example8` at 0.89 comes out with large right-angled
transparent blocks — 10.5 dB PSNR against the same frame rendered full-size and
downscaled, with the *alpha* channel at 6.5 dB, which is the tell: something is
writing alpha 0 over the frame. The only path that writes without blending is
the `colorBlendMode` arm of `composite_layer_blended`, which replaces the
destination with `dst.a` taken from the backdrop copy. So the suspect is a
layer whose backdrop rectangle and backdrop *target* now disagree about which
space they are in — `blend_backdrop` is still handed the authored canvas size
for particle layers while `full_rect` is in render pixels, and
`scene_example8`'s layer 30 is a soft-light layer whose rect (`-152,884
5877x3306`) extends outside the canvas on three sides, which is exactly where a
space mismatch would show up first. Not yet confirmed.

That diagnosis stands, and the fix is not to chase it: the bug is the *shape* of
the attempt. Scaling at the end means two coordinate spaces exist at once and
every quantity has to be moved by hand — `full_rect`, `blend_backdrop`'s size, a
composition layer's `region` target, both particle scales — so missing one is a
matter of when, not whether.

**What landed instead: scale at the source.** `prepare_static` already takes an
`Option<Resolution>` and threads it through `canvas_for` as `Canvas::scale`,
which `to_pixels`, `extent` and `static_particle` all read — the still exporter's
`--resolution` path, never wired to the simulator. `simulate` now passes one, so
every layer texture is decoded *directly* at render size, every particle
placement is resolved in render pixels, and `StaticScene::width/height` is the
render canvas. Nothing downstream knows the difference, which is the point:
there is only one space, so no quantity can be left behind in the other. It also
resamples once rather than twice, and `warp_frame` gets cheaper for free, its
output size coming from the (now scaled) `rect_px`.

The cost is that the resolution has to be known before the groundwork runs, and
only an `ActiveEventLoop` can name a monitor — so `prepare_static` moved out of
`run` and into `open_window`, and `App::static_scene` became an `Option` built
there. `SIMULATE_SCALE=<factor>` overrides the monitor, which is the only way to
compare two scales without moving machines.

Verified three ways. The frame cost reproduces the table above exactly — 44 ms
at 1.0, 20 ms at 0.667, 11 ms at 0.5 on `scene_example8`, or **19 → 42 → 69
fps**. The alpha channel, which is what gave the old attempt away at 6.5 dB, is
now **bit-identical** (`a:inf`) between a half-scale render and the full-scale
render downscaled to match, on `scene_example3`, `scene_example5` and
`scene_example8` alike, with colour at 24–36 dB, which is ordinary resolution
loss and not structure. And `scene_example5`'s 5824x3264 comes back 2912x1632,
so the non-16:9 canvas scales uniformly rather than being fitted by width.

### 4.19 Measured against real Wallpaper Engine, second round

§4.12's captures are gone and its numbers are not comparable to these: those were
taken before the bloom, the sprite-coverage and REFRACT fixes (§4.13, §4.14) and
before particles moved to the GPU (§4.17). A fresh set was taken on a Windows box
running the real thing — seven wallpapers, lossless 1920x1080 `CopyFromScreen`
grabs, each reloaded through `wallpaper32.exe -control openWallpaper` with a
stopwatch started when the control call returned and the frame taken at a recorded
~10.02 s. They live in `papers/_we_captures/`, ignored like the rest of `papers/`.

Two things about the captures decide how to read them. The desktop is **1920x1080**,
so Wallpaper Engine renders `scene_example8` at half its authored 4K canvas and ours
has to be downscaled to match — the same finding §4.18 reaches from the performance
side, from the other direction. And a taskbar occupies the bottom ~44 px of every
frame, excluded from every number below.

Only two of the seven are not clean baselines: `scene_example6` has "Screen water
flow" and "Screen raindrops" switched on where both default to off, and
`scene_example1` runs at `rate: 200`, so its capture sits at a `g_Time` of ~20.06 s
rather than ~10.03 s. `scene_example6` and `scene_example8` also carry a text layer
driven by the real system clock, which no `g_Time` will ever match.

| scene | PSNR | our luminance | reference |
|---|---:|---:|---:|
| ex1 ATRI | 25.22 | 188.6 | 190.8 |
| ex2 Dusk Town | 29.88 | 153.3 | 152.6 |
| ex3 Hope | 14.73 | 162.7 | 133.1 |
| ex4 Into the night | 23.82 | 62.5 | 62.1 |
| ex5 听星·伊蕾娜 | 19.73 | 83.0 | 82.5 |
| ex6 Rainy Day | 14.77 | 42.0 | 43.6 |
| ex8 Matte Clouds | 19.44 | 91.5 | 77.3 |

**There is no global tone or colour-space error, and that is now settled rather
than suspected.** §4.14 rejected a gamma by argument; this rejects it by
measurement. Binning every pixel by the reference's own value and taking our mean
in each bin gives, for `scene_example2` and `scene_example4`, a deviation of at
most 2 levels anywhere from black to white — an identity transfer. Whatever is
wrong with ex3 and ex8 is *something in the frame*, not a curve over it, which is
a far smaller search space than a curve fit.

For ex3 the same transfer is a flat **+35 to +40 levels at every input level** up
to ~200 — the signature of a uniform veil laid over the picture. `SIMULATE_LAYERS`
finds it in one layer: compositing 0–13 gives luminance 140.1, and adding layer 14
alone — a `particles/presets/fog1.json` system with `instanceoverride`
`{alpha: 0.3, rate: 0.6}` — takes it to 162.9 and costs 1.8 dB. Solving
`162.9 = 140.1(1-a) + 255a` puts that layer at a 20 % white veil over the whole
canvas. The override *is* read and applied (`particle.rs` folds `alpha` into the
sprite weight and `rate` into the emission rate), so the surplus is not a dropped
field. (`rate` is really the system's playback speed: §4.41. As many are alive either way.)

Two mechanisms proposed for it are ruled out, recorded because both are plausible
enough to be proposed again. It is **not** population: the preset's emitter rate is
1.5 and the override 0.6, so the effective rate is 0.9/s against a `maxcount` of 20
— the cap never binds, `rate` does exactly what it should, and tracing the slots at
this timestamp gives ~4 live particles, matching rate x lifetime. And it is **not**
sprite energy: the preset draws `particle/smoke/smoke2`, not fog, and decoding that
texture out of a real Wallpaper Engine install measures `mean(rgb·a)` = 0.4332
against our hand-drawn stand-in's 0.407 — 6 % apart, not the 8x an earlier guess
assumed. (`particle/fog/fog1` measures 0.0502 against the 0.052 already recorded in
§4.14, which is what makes the smoke number trustworthy.)

One thing found while measuring those textures does need fixing, though it is
appearance rather than luminance: **nearly every stock particle texture is a
spritesheet, and nothing here reads one.** `smoke2.tex-json` and `fog1.tex-json`
both declare `"spritesheetsequences": [{"duration": 1, "frames": 64, "width": 128,
"height": 128}]` — the 1024x1024 image is 64 frames of 128x128, and a particle is
meant to sample one cell and animate through them over its life. We draw the whole
sheet as one sprite, so a fog puff renders as an 8x8 grid of puffs. Across the
engine's `materials/particle/` tree: fog1/2/3 and fire1 and bubble3 and
energyball and lightning1 at 64 frames, fire3 at 128, explosion1 at 72, lightning3
at 50, jellyfish1 at 36, all ten `leaves*` at 30, fire2 and lightning2 at 32, wave
at 24, fish1 at 16, debris1 at 8, rosepetals at 5, rain1 at 4. Several have
fractional cell sizes (170.6667, 85.334, 102.4), so the grid does not divide evenly
and the UV maths has to carry that. Mean energy over a sheet equals mean energy over
a cell, so this is unlikely to move the veil — it is the "sprites remain plausible
rather than identical" note in §4.15, finally named.

For ex8 the surplus is +15 levels through the dark and middle range and nothing at
the top, and it is **the same veil**. Compositing its six image and composition
layers without any of its 40 particle systems gives luminance **78.3 against the
capture's 77.3** — within 1.3 % — and collapses the transfer to within a few levels
from reference level 32 upward. That is **+2.0 dB** (19.69 → 21.73) from one
change. So ex3 and ex8 are one bug wearing two presets, worth about 2 dB on each,
which made particle sprite deposition the largest defect in the corpus at the time
of writing. **§4.20 found it and the size divisor took most of it** — the figures
in this paragraph are the diagnosis, not the standing state; see §4.22 for where
the corpus actually sits. A fix has to be tested against both: ex3 reaches +22.8 levels
from ~4 live particles in one system where ex8 reaches +15 from forty systems, and
two such different system counts landing on a similar total veil is itself evidence
that the error is per-*sprite* rather than per-particle or per-system.

Two things that are **not** causes, both measured rather than argued. Scene bloom
contributes nothing to the lift: `SIMULATE_BLOOM=off` moves the dark-end delta from
+20.1 to +19.9 and leaves the mid-range identical, so the "over-wide bloom scatter"
reading an earlier draft of this section carried is wrong. And there is no second,
independent problem with the base frame — an earlier measurement of the dark upper
sky as "brighter and warmer" than the capture was taken on a frame that still had
all forty particle systems in it. The warm cast *was* the veil.

What was separately real on ex8 is layer 30, "Basic Clouds Movement" — soft light,
scale 3.06, roll 0.103, rect `-152,884 5877x3306`. It composited a bright band with
a hard tilted edge across the upper sky. The cause: a `colorBlendMode` layer's
backdrop was copied over the layer's *rect*, but the quad is drawn rolled about its
centre, so the rotated overhang — 293 rows for this layer, reaching canvas row 591
where the copy starts at 884 — sampled past the end of the copy and clamped,
smearing one frame row down every column. Copying over the rolled quad's own
bounding box instead, clipped to the canvas, removes it; worth +0.25 dB, and it
drops that layer's backdrop target from 19 megatexels to at most the canvas.

Two dead ends worth not re-running. `pow` with a negative base is undefined in
GLSL and `workshop/2098390419/scroll` relies on D3D folding `pow(v, 2.0)` into
`v*v` — but a shim that mirrors the sign for integral exponents changes the frame
by **exactly zero bits** on this driver, which evidently already folds it. And
`blurprecise`, the obvious suspect for a smear, cannot be one: its offsets are
`g_Scale / g_TextureNResolution`, and `SIMULATE_TRACE` confirms the resolutions it
is handed are the real target sizes, putting its widest tap at about two pixels.

### 4.20 The fog veil: what it is not, and the one number that moved

The veil §4.19 measures — ~2 dB on both `scene_example3` and `scene_example8`,
the largest remaining defect in the corpus — is **not** a sprite-energy error,
and most of this section is the list of things it is not, so they are not
re-suspected.

**Ruled out, each by measurement:**

- *Sprite energy.* The stand-in was suspected of being uncalibrated because
  `smoke` is absent from §4.10's table and from the test. It is not: the table
  in `tools/make_sprites.py` carries a measured `particle/smoke/smoke2` at
  0.462, and decoding the real texture from an install gives energy 0.4332
  against our stand-in's 0.407 — **6% off, not the 8x the comparison against
  our own `fog` stand-in suggested**. Real smoke really is ~8x denser than real
  fog (0.433 vs 0.050), so that ratio is correct and is not a defect.
- *Sprite shape, in the ordinary sense.* The predicted veil from
  `mean_energy x weight x count` already matches the observed one, so the
  deposit is arriving at the sprite's mean, not at a too-bright core.
- *Blend mode.* `materials/presets/fog1.json` really is `additive`.
- *Population.* `rate: 0.6` works: effective rate 0.9/s against `maxcount` 20
  means the cap never binds, and the system has 5 particles alive at t=10.026 —
  which is `rate x lifetime`, as it should be. An earlier claim here that
  "`maxcount` is a hard slot count so `rate` does nothing at steady state" is
  true of the code and false of this preset.
- *Scene bloom.* `SIMULATE_BLOOM=off` leaves `scene_example8`'s dark-end lift
  essentially unchanged (§4.19).

**Neither available knob has an optimum.** Sweeping sprite energy and particle
radius on `scene_example3` against the capture both improve monotonically
toward the no-fog baseline and saturate there — energy peaks at 16.71 dB
(against 14.75 at the calibrated value and 16.67 with the layer dropped
entirely), radius at 16.75 and still climbing at 0.25x. A knob with no interior
optimum is not the defect; both are just dialling the layer out.

**The one number that moved.** Running `scene_example3` with `--we-assets`
against a real install, so the fog systems draw the genuine
`particle/smoke/smoke2` instead of our stand-in:

| `scene_example3` at t=10.026 | PSNR vs capture |
|---|---|
| our stand-ins | 14.75 dB |
| **real textures** | **15.89 dB** |
| layer dropped entirely | 16.67 dB |

**+1.13 dB from the sprite artwork alone**, at an energy calibrated to within
6%. So shape does matter here — just not through the core. The reason is
geometry: these particles are drawn at radius 2891–7036 px on a 3840 px canvas,
2–4x the canvas width, so only the sprite's **central ~27%** is ever on screen.
Our stand-in is one Perlin puff, whose centre is denser than its mean; the real
texture is a 64-cell spritesheet, effectively uniform, whose centre *is* its
mean. Calibrating a stand-in's whole-image mean is only sound while the whole
image is visible, which for these systems it never is.

That is the same fact §4.19 found from the other end: every stock particle
texture is a spritesheet (`spritesheetsequences`, 64 frames of 128x128 for
`smoke2` and `fog1`) and nothing in `tex.rs`, `sprite.rs` or `particle.rs`
reads the field. Note the two fixes pull opposite ways and must land together:
sampling one cell would make the real-texture path draw a single puff, which is
structurally our stand-in — so it would give back most of the +1.13 dB unless
the size question below is settled first.

**Settled: `size` needed a divisor, and it is 3.22** (`SIZE_DIVISOR`). *Superseded: it is 2, see §4.38.*

The wrong answer first, because it is instructive. "An object's `scale` should
stretch the system's space but not its sprites" improves *every* corpus capture
— ex2 +0.69, ex3 +1.99, ex4 +0.00002, ex5 +0.36, ex8 +1.34 — and is wrong. All
five of those scenes carry a particle scale *above* 1, so dropping it shrinks
the sprite, and shrinking the sprite is what scored. A uniformly-signed sample
is not a cross-validation. Wallpaper Engine's own showcase for this preset,
`assets/presets/fog/previewfog1`, has scale **0.515**, where that change makes
the puff nearly twice as large.

The showcases are the evidence. There are 66 of them under
`assets/presets/*/preview*/`, each a small canvas holding one system and
nothing else. There is no common framing ratio — a dust-mote showcase and a fog
bank are not framed alike, and the radius/canvas spread at no correction runs
0.00 to 1.61 — so the median says nothing. The *ceiling* does: at no correction
four showcases draw the sprite larger than their own frame, `previewfog1` at
3.2 canvas widths. The smallest divisor for which none of the 66 overflows is
**3.22**, and `previewfog1` and `previewfog2` put that ceiling within 4% of
each other from different sizes (1600 vs 1700) and different authored scales
(0.515 vs 0.468).

Three independent routes agree: that ceiling; the veil being +32 levels where
the capture wants +3, which is 10.2x of area and so 3.2x of radius; and a fit
against the five captures, which improves all five over a peak so flat
(0.013 dB across 3.6–4.8) that it cannot choose between 3.22 and 4 — so the
showcases set the value and the fit only corroborates it.

| scene | before | after | delta |
|---|---|---|---|
| `scene_example2` | 29.98 | 30.68 | +0.70 |
| `scene_example3` | 14.75 | 16.73 | **+1.97** |
| `scene_example4` | 23.92 | 24.42 | +0.50 |
| `scene_example5` | 19.76 | 20.14 | +0.38 |
| `scene_example8` | 19.51 | 21.69 | **+2.18** |

`scene_example4` is the discriminating case: its particle objects sit at scale
1.0, so the scale hypothesis could not move it at all, and the divisor both
moves it and improves it.

**Still open: what the divisor means.** Nothing yet explains where a factor of
~3.2 comes from. It is close to pi, and that is probably noise — the derivation
assumes `previewfog1` fills its frame exactly, and 90% or 110% instead swings
it between 2.9 and 3.5, a range that covers pi comfortably. It is committed as
a measured constant for that reason.

**Worth building: a regression test with no capture in it.** "No preset
showcase draws its particle larger than its own canvas" is a property over 66
scenes that ship with the engine, needs no GPU and no Windows box, and would
have rejected the scale-dropping version immediately — that change puts
`previewfog1` at 3.1 canvas widths. It has to be gated on `WE_ASSETS`, since
the showcases are engine assets (§5.2). A first attempt is not in the tree: it
read every showcase but resolved none of them to a size, and was dropped rather
than committed half-working.

### 4.21 Text layers run their own script

A text layer's string is usually not a string. It is an ES module over a host
Wallpaper Engine provides, and what `scene.json` stores beside it is the
design-time preview the editor last saw — frozen. `scene_example3` and
`scene_example8` both ship clocks reading `"12:34"`, and a wallpaper that has
been running for years still showed `12:34`. Where the preview was never
drawable at all (`"<Date>"`, `"<Time and Date>"`) the layer was dropped, which
is two of the corpus's layers.

`scene/script.rs` runs them, on QuickJS through `rquickjs`. A pure-Rust engine
was the alternative; QuickJS won because these are real ES2020 leaning on
`Date`, which has to agree with the system clock the wallpaper's user is
reading, and it builds from bundled C in seconds with nothing installed.

Only one contract is implemented, and the boundary is deliberate:

```js
export var scriptProperties = createScriptProperties()
    .addCheckbox({ name: 'use24hFormat', value: true })
    .addText({ name: 'delimiter', value: ':' })
    .finish();

export function update(value) { … return value; }
```

Build `scriptProperties` from the declared defaults, overlay the layer's own
settings from `scene.json`, call `update` with the stored value, take what comes
back. Wallpaper Engine's scripting goes much further — it drives layer
positions, colours and visibility, and exposes `engine`, `thisLayer` and the
`wevector`/`wecolor` modules — and none of that is here. Anything outside the
contract fails, and a failure falls back to the stored value, which is exactly
where this stood before. Several corpus layers carry only event hooks
(`mediaPropertiesChange`, needing now-playing media we do not have) and take
that path.

Two format details. The script has to be **hoisted before the driver strip**,
the same trick as `hoist_alpha_tracks` (§4.15): `script` and `scriptproperties`
are themselves driver keys, so `strip_driven_values` would collapse the whole
`text` object to its `value` and throw the script away. The properties are
parked as a raw `Value` rather than resolved, precisely so the strip walks them
on its way past and leaves plain values behind — their entries are driven too
(`{"user": "_24hourformat", "value": false}`). And `export` is rewritten to a
plain declaration rather than a module loader being wired up: these are
single-file scripts with no imports between them, so a module graph would be
plumbing with nothing to resolve.

All seven scripts in the corpus run. `scene_example8`'s "time and date" and
`scene_example6`'s "Date" were omissions and now draw; `scene_example3`'s,
`scene_example6`'s and `scene_example8`'s clocks now read the wall clock instead
of `12:34`. Verified against the real thing by shape rather than by pixels — the
capture's own overlay reads `PM 02:04 / Sep. 10 2026` and ours reads
`PM 10:26 / Sep. 10 2026` at the same place in the same format, which is the
most a clock can be checked against a capture taken at another hour.

### 4.22 Where the corpus sits, and what the next defect is

§4.19's table is the diagnosis that led to §4.20; this is the standing state
after it. Same captures, same timestamps (~10.026 s, ex1 at ~20.06 s because it
runs at `rate: 200`), and the same convention, which is now written down because
it was not: **709 luma, full range, over the top 1036 rows** — the taskbar's
bottom 44 px excluded — with our canvas-resolution frame lanczos-downscaled to
the capture's 1920x1080. That convention reproduces §4.19's reference column
exactly on all seven scenes, so the two tables are comparable. Every figure in
this section is at `SIMULATE_SCALE=1`, the authored canvas — since §4.18 the
default is the monitor's, which would otherwise make the numbers depend on which
machine ran them (§4.23).

| scene | PSNR | vs §4.19 | our luminance | reference |
|---|---:|---:|---:|---:|
| ex1 ATRI | 25.22 | +0.00 | 188.6 | 190.8 |
| ex2 Dusk Town | 30.52 | +0.64 | 152.5 | 152.6 |
| ex3 Hope | 16.70 | **+1.97** | 136.0 | 133.1 |
| ex4 Into the night | 24.32 | +0.50 | 62.2 | 62.1 |
| ex5 听星·伊蕾娜 | 20.10 | +0.37 | 82.2 | 82.5 |
| ex6 Rainy Day | 14.74 | −0.03 | 40.4 | 43.6 |
| ex8 Matte Clouds | 21.69 | **+2.25** | 81.6 | 77.3 |

**The particle veil is closed.** It is worth stating as an ablation rather than
as a table delta, because that is the measurement §4.19 used to name it.
Dropping *both* of `scene_example3`'s fog systems now moves it by **−0.03 dB**
(16.70 → 16.67) where §4.19 measured layer 14 alone costing **1.8 dB**; dropping
all forty of `scene_example8`'s particle systems now buys **+0.16 dB** where it
bought **+2.0 dB**. Particles went from the largest defect in the corpus to
within noise of free, and the surviving luminance surplus is not theirs — ex8 is
still 2.8 levels bright with every particle system switched off.

**What is left is not a curve over the frame.** Fitting the best per-channel
gain+offset from our frame onto the capture — the strongest global tone
correction that exists — buys +0.02 dB on ex2, +0.21 on ex3 and +0.75 on ex8. So
§4.19's finding survives the fix: whatever is wrong is *in* the frame.

**It is registration.** Searching one integer (dx, dy) for the whole frame:

| scene | best shift | PSNR at (0,0) | shifted | gain |
|---|---|---:|---:|---:|
| ex2 | (0, 0) | 30.51 | 30.51 | **+0.00** |
| ex1 | (0, +1) | 25.20 | 26.14 | +0.94 |
| ex3 | (−5, +6) | 16.68 | 20.07 | **+3.39** |
| ex4 | (0, −5) | 24.12 | 26.48 | **+2.35** |
| ex5 | (−4, −3) | 19.97 | 21.80 | +1.83 |
| ex6 | (−9, −6) | 14.69 | 14.99 | +0.29 |
| ex8 | (+10, −2) | 21.64 | 22.05 | +0.41 |

ex2 is the control that makes the rest readable: a scene that is *already*
registered gains exactly nothing from being allowed to move, so the gains
elsewhere are not the search finding slack in a noisy comparison. The two
shallow fits — ex6 and ex8, both under half a dB — should not be read as
offsets at all; their minima are flat and the shift they name is arbitrary.

Candidate causes, of which §4.24 rules the first one out:

- ~~**Camera parallax is not implemented.**~~ `general.cameraparallax` is true on
  ex3 (amount 0.1) and ex8 (0.5), every object in those scenes carries a
  `parallaxDepth`, and `rg parallax src` returns one comment
  (`simulate.rs:726`, "shake and parallax belong there") — so the gap is real,
  but §4.24 shows the arithmetic cannot produce this signature. ex8 separately
  sets `camerashake: true`, which *is* time-varying and is why ex8 cannot be
  registered against a capture at a single instant at all.
- **Non-16:9 canvases.** ex5's `orthogonalprojection` is 5824x3264 — 1.7843
  against the display's 1.7778 — so it has to be fitted and cropped to 16:9, and
  a different fit convention is a translation. ex1 (7680x4320) and ex2
  (3840x2160) are exact multiples and land at (0, +1) and (0, 0).
- **ex4 is a per-layer placement bug, not a frame offset.** Parallax off, shake
  off, zoom 1.0, canvas an exact 2x, and its shift is not uniform — the top-left
  and top-right regions want dy −3 and −2 for almost nothing (rms 9.7 → 9.2),
  while the lower-centre region wants **dy −6 and halves its error** (20.8 →
  10.6). One layer is about 12 canvas pixels too low.

`scene_example3`'s error is concentrated in the two side building layers and the
top-left sky — 37 % of the frame's squared error in the top-left three cells of
a 6x4 grid, 18 % in the right column, against 0.6 % in the featureless bright
sky between them, which is the signature of misregistration rather than shading.
An earlier reading of this section called that residual a *uniform* shift, and
§4.24 then called it a scale; §4.25 maps the whole field and it is a uniform
shift of everything *plus* the two side layers displaced on top of it.

**ex6 is not a baseline and should stop being read as one.** Its capture has
"Screen water flow" and "Screen raindrops" switched on where both default to
off (§4.19), and the transfer says exactly that: binned against the reference we
are +13 levels in the darkest bin and **−203 in the brightest**, with the bright
bins covering under 0.5 % of the frame — missing specular highlights, not a tone
error. Its 14.74 dB is the corpus's worst number and is measuring a
configuration difference.

Renders remain byte-identical across runs (`scene_example3` at t=10.026, same
sha1 twice), so every number here is reproducible rather than sampled.

### 4.23 What rendering at the display costs, and the one scene that pays

§4.18's render scale is a 4x performance win and it is not free. Measured the
same way as §4.22, against the same captures, comparing a full-canvas render to
one at the scale Wallpaper Engine itself used — 1920 wide, the capture machine's
display:

| scene | canvas | at 1.0 | at display scale | delta |
|---|---|---:|---:|---:|
| ex1 ATRI | 7680x4320 | 25.22 | 25.59 | +0.37 |
| ex2 Dusk Town | 3840x2160 | 30.52 | 30.29 | −0.23 |
| ex3 Hope | 3840x2160 | 16.70 | 16.92 | +0.22 |
| ex4 Into the night | 3840x2160 | 24.32 | 24.96 | +0.64 |
| ex5 听星·伊蕾娜 | 5824x3264 | 20.10 | 20.29 | +0.19 |
| ex6 Rainy Day | 1920x1080 | 14.74 | 14.74 | ±0 |
| ex8 Matte Clouds | 3840x2160 | 21.69 | **19.89** | **−1.80** |

Five of seven get *closer* to the capture, which is the expected direction:
rendering where Wallpaper Engine rendered is more faithful than rendering
elsewhere and resampling. ex6 is the control — its canvas is already 1920x1080,
the scale is exactly 1.0, and the frame is unchanged to the bit.

**ex8 is the exception, and the cause is one of its own shaders.** At half scale
it grows a bright orange sun disc in the upper left that neither the capture nor
our own full-scale render has. It is not the scene bloom — `SIMULATE_BLOOM=off`
leaves it exactly there — and `SIMULATE_LAYERS=0` puts it in the `MAIN` layer's
chain alone. That chain's third effect is
`effects/workshop/2487531853/lens_flare_sun`, whose fragment shader opens with

```glsl
vec2 uv = v_TexCoord.xy / g_Texture0Resolution.y / u_Scale * 100 - 0.5;
```

— the flare's whole coordinate space is divided by the frame *height in pixels*,
so the flare is half the size at twice the resolution. It was authored against
one resolution and is a different picture at any other. We are not wrong to draw
it; the shader is resolution-dependent by construction.

The disc itself is not the cost, though, and measuring that is what stops this
being a guess: masking a 480x480 box around it moves the half-scale number by
0.03 dB (19.89 → 19.86). The loss is frame-wide — the clouds also come back
colder and the lit rims harder — and all four of `MAIN`'s effects read
`g_Texture0Resolution`. So ex8's 1.8 dB is the honest price of running a chain
of resolution-sensitive shaders at a resolution their author did not use, and it
is a property of that wallpaper rather than a defect to fix.

The default stays monitor-derived regardless. A wallpaper engine cannot spend a
4K frame budget on a 1080p display, and five of seven scenes are better for it;
`SIMULATE_SCALE=1` is there for when a comparison needs the authored canvas.

### 4.24 Cross-referenced against `linux-wallpaperengine`

`Almamu/linux-wallpaperengine` (GPL-3.0, C++, checked at `b016d7d`, 2026-06-09)
is an independent reimplementation of the same runtime, and it is a *second
kind* of evidence: everything else here is measured off captures, where this is
somebody else's reading of the same formats. It is not authoritative — it is a
reconstruction too — but where it and a measurement agree the question is
closed, and where it contradicts a guess of ours, the guess is the thing to
re-examine. It renders through Wallpaper Engine's own installed shaders, so it
settles what the *host* does and deliberately says nothing about what the
shaders do.

(§4.33, on native WE: the model below is wrong at rest. WE pushes each root layer away from a focus
point, `amount * depth * (origin - focus)`, so an off-centre layer moves even with the cursor centred —
which is what §4.25's ex3 offsets are. The conclusion about §4.22's *global* shift still stands.)

**It rules parallax out as §4.22's registration cause.** The model is scene-wide
displacement, per-layer application:

```
displacement = mix(displacement, (mouse_uv - 0.5) * amount * mouseInfluence,
                   clamp(delay * dt, 0, 1))              // CScene.cpp:304
offset       = (parallaxDepth + amount) * displacement * sceneWidth   // CImage.cpp:1110
```

Two consequences. At rest the displacement is zero, so an unparallaxed render is
*correct* for a centred cursor. And the offset is scaled by each layer's own
`parallaxDepth`, so parallax can never move the whole frame by one vector —
which is exactly what §4.22 attributed to it.

~~**What `scene_example3` actually has is a horizontal scale error.**~~ Wrong
too, and for the same reason: three regions are not enough to tell a warp from a
pile of per-layer offsets. §4.25 measures the whole field and it is piecewise
constant. The region measurements below stand; the reading of them does not.
Re-measuring with regions that each sit inside a single layer, rather than the
mixed regions §4.22 used:

| region | layer | `parallaxDepth` | best shift | rms |
|---|---|---:|---|---|
| x60+340 | `layer_04` (left buildings) | −0.35 | **dx −26**, dy +4 | 40.4 → 26.1 |
| x1500+380 | `layer_05` (right buildings) | −0.35 | **dx +23**, dy +4 | 43.8 → 36.9 |
| x660+300 | `layer_01` (background) | −0.50 | dx −5, dy +6 | 52.3 → 11.6 |
| x700+420 y790 | foreground | −0.15/−0.10 | dx −5, dy +5 | 20.4 → 11.6 |

The two side layers are at the *same* depth and move in *opposite* directions,
which no translation and no parallax can do. Solving `dx = (s−1)(x − 960)` gives
s = 1.036, 1.032 and 1.033 from the first three rows independently, which looked
like a 3.4 % horizontal stretch about the canvas centre — but a three-point fit
cannot distinguish that from two layers displaced outward, and §4.25 shows it is
the latter.

**Two placement details we do not implement, and neither is it:**

- **`alignment`.** `CImage::updateScenePosition` offsets a layer's rectangle by
  half its *scaled* size when the string contains `top`/`bottom`/`left`/`right`.
  `rg alignment src` finds the word only in `text.rs` and an unrelated comment
  in `still.rs`, so the image path never reads it. Every object in all seven
  scenes is `"center"`, which is the branch that does nothing, so this is a gap
  in coverage and not a defect anywhere we can measure. *Implemented since: the wider library uses it (§4.38).*
- **Padded textures.** `uploadGeometryBuffers` corrects the UVs whenever
  `textureWidth != realWidth` — a `.tex` may store a power-of-two padded image.
  Ours never sees the padding: every ex3 layer is an *embedded* png or jpg whose
  mip0 is the real size (`layer_01` is `image 3840x2160  texture 4096x4096`, and
  the decoded mipmap is 3840x2160), so `texture_width` describes the GPU slot
  lwe allocates, not the pixels `decode_rgba` hands back. ~~The correction is a
  no-op for us by construction.~~ True of ex3 only: raw and DXT textures *do*
  decode to the padded size, and ex4/5/6 are full of them — §4.28.

**It also gives two numbers for the particle size question (§4.20).** Their size
initializer is `(min + t·(max−min)) · sizeOverride / 2.0` and their no-
initializer default is `20.0 · sizeOverride` where ours is `32.0`. Our
`SIZE_DIVISOR` is 3.22 ≈ **2 × 1.61**, and that factor of two is now
independently attested rather than fitted; 32/20 is 1.6 as well. That is not a
derivation, but it is the first evidence that the constant decomposes rather
than being one empirical number, and it is the thread to pull.

**And it specifies the spritesheet gap (§4.19) completely.** The header carries
`spritesheetCols/Rows/Frames/Duration`; the per-particle frame index is encoded
into the vertex `lifetime` attribute as `frame / numFrames`, which WE's own
shader reconstructs with `floor(lifetime · numFrames)` for the cell and
`frac(...)` to blend toward the next; `animationMode == "randomframe"` sends
`(frame + 0.5) / numFrames` instead, centred to keep the blend off a cell edge.
That is enough to implement without a Wallpaper Engine install to check against.

For §14 it is a second data point rather than a decision: separate output
drivers per display server (`Render/Drivers/{GLFW,Wayland}OpenGLDriver`), audio
capture as a first-class subsystem (PulseAudio → the audio-response uniforms),
an `Input/InputContext` feeding the mouse, and QuickJS for scripting — the same
engine §4.21 picked, arrived at independently.

---

### 4.25 The whole displacement field, and why ex3 is still open

§4.22 and §4.24 each fitted a model to three or four sampled regions and each
got a different answer. The mistake is the sampling, so stop sampling: block-
match the *entire* frame against the capture and look at the field. 120×100
blocks, integer search to ±55 px, and a contrast gate that prints `.` rather
than a fake zero for a block with nothing to match (a flat sky block minimises
everywhere). `scratchpad/flowmap.py`.

```
ex3          x90      x210      x330      x450  …    x1410     x1530     x1650     x1770
y80      -30, +4   -30, +4    -5, +6    -5, +6       -5, +6    -5, +6    -5, +6    -5, +6
y380     -30, +4   -30, +4   -30, +4    -5, +6       -5, +6    -5, +6    -5, +6   +23, +5
y580     -30, +4   -30, +4   -30, +4    -5, +6       -5, +6    -5, +6    -5, +6   +23, +4
y780     -30, +4   -30, +4   -30, +4    -8, +7       -5, +6    -5, +5   +20, +3   +23, +4
y880      -5, +6    -5, +6   -30, +4    -8, +6       -4, +5    -5, +6   +23, +4   +23, +4
```

Piecewise constant, with boundaries that follow layer silhouettes — not a warp.
A warp's field varies smoothly with position; this one takes three values. A
second measurement agrees: sweeping a scale-about-centre plus translation over
the whole frame (`warp_psnr.py`) peaks at **sx = 1.004**, i.e. no scale, and
buys +2.4 dB (17.60 → 19.99) from the translation alone. §4.24's s ≈ 1.034 was
three points of a step function fitted with a straight line.

So the residual is **one global translation plus exactly two displaced layers**.
Reading offsets as *Wallpaper Engine minus ours*, in capture pixels:

| layer | `parallaxDepth` | `origin.x` | `cropoffset` | offset |
|---|---:|---:|---|---:|
| `layer_01` background, `layer_tree` | −0.50 / −0.15 | 1920 / 1916 | — / (0, −796) | **+5, −6** |
| `layer_grass` | −0.10 | 1200 | (−719.5, −805) | +2, −5 |
| `layer_04` left buildings | −0.35 | 377.2 | (−1436.5, 0) | **+30**, −4 |
| `layer_05` right buildings | −0.35 | 3437.4 | (+1422.5, 0) | **−23**, −4 |

The two buildings layers are each pulled ~50 canvas px *toward the centre*
relative to everything else. Within a layer the offset is constant to ±1 px
across 240 px of width, so Wallpaper Engine scales their content by the same
1.04 we do — they are translated, not resized.

What that rules out, all of it checked rather than assumed:

- **Parallax.** Equal depth, opposite sign (§4.24). Fitting the two depths that
  do differ gives offsets in a ratio of 6 where the formula demands 0.625.
- **`alignment`, padded UVs.** Both no-ops here (§4.24).
- **Scripts.** ex3's only three are the clock text layers' own.
- **`cropoffset`**, the one field in these models we do not read, and the only
  per-layer quantity that flips sign between `layer_04` and `layer_05`. Scaling
  the layer about the *uncropped* artwork's centre instead of the crop's —
  `origin − (scale−1)·cropoffset` — predicts +28.8 and −28.5 against the
  measured +30 and −23, which is tempting. It is still wrong: the same formula
  puts `layer_tree` 16 px higher than it is, and that layer is a dense branch
  silhouette measuring a clean +5 across the bottom of the frame.

Which leaves a per-layer displacement with no attribute to hang it on. The
cheapest thing that would settle it is a second capture of the same scene with
the cursor parked somewhere known — it separates anything mouse-driven from
anything static in one shot — and that needs the Windows machine, so this is
**parked, not solved** — solved in §4.33: it is camera parallax at rest, which displaces a root layer by
`amount * depth * (origin - centre)`, and predicts these two layers at +27 and −26.5. It is worth ~3 dB on ex3 and nothing elsewhere: no other
scene in the corpus has a layer carrying both a non-unit `scale` and a
`cropoffset`, which is the pair ex3's anomaly lives on.

One unrelated thing the survey turned up: **`scene_example5`'s canvas is
5824×3264**, aspect 1.7843, which is not the display's 16:9. Every other scene
matches. Whatever Wallpaper Engine does to fit a mismatched canvas — letterbox,
crop, or stretch — we do none of it, and that is the likelier story for ex5's
own registration residual than anything ex3 shares.

---

### 4.26 Sprite sheets, and the reason the corpus cannot show them

§4.19 listed particle spritesheets as a gap and §4.24 recovered the whole spec
from `linux-wallpaperengine`. Building it turned out to be easy and *verifying*
it turned out to be the interesting part.

**The data was already in the file.** A `.tex` whose flags carry `IsGif` has a
`TEXS` chunk after its mipmaps — the bytes the `tex` subcommand used to shrug
off as `trailing bytes (sprite/gif data?)`. It is a frame table: a count, then
per frame a duration and a rect. `birds_128x120x16` has sixteen 128x120 rects
in a 1024x241 texture at 0.0625 s each, so eight columns, two rows, a one-second
cycle, and a slack row that is padding rather than a third row. Two details are
worth keeping:

- **The grid is also the test.** Deriving `cols = round(width / cell_width)`
  from the first frame gives 1x1 for a real gif, which cannot hold its own
  frames — so `cols * rows >= frames` is what separates a sheet from a gif, and
  without it every animated texture would be sliced down to its first frame.
- **Cut by each frame's rect, not by the grid**, or the 241st row leaks into
  the bottom row of cells.

Each cell becomes its own `SpriteTable` slot. That is the whole reason no
renderer changed: a `DrawItem` already names a slot, so choosing a cell is
choosing a slot, and both the GPU path and tiny-skia got the feature for free.
Cell choice followed the frame times scaled by `sequencemultiplier` (a sheet plays over a
life instead: §4.41), except under
`animationmode: "randomframe"` — eight of the corpus's nine animated presets —
where each particle freezes on a cell drawn from its own emission index, stable
across frames with nothing stored.

**And then it changes nothing you can see, for two separate reasons.** The
corpus has exactly two sheets. One is the pair in the `2446129945` pack (ex6,
ex8), whose slot-0 texture is named `particles 256x1280 blank` and is: rendering
ex8 at `t=20`, when its `Rain2` system is fully populated, moves the frame by
**98.6 dB** — nothing. The other is the birds, and the birds are not drawn at
all. The seven-scene table is unmoved (ex3 16.70 → 16.69, the rest identical),
so this is checked in on a fixture test that builds a `.tex` byte by byte rather
than on a picture.

**Which turned up a defect — though not, it turned out, *the* one.
`controlpointattract` ignores which control point it names.** §4.27 fixes this
and finds that it was never why the birds were missing. The operator read

```rust
// The only control point any preset attracts to sits at the system origin;
// `scale` is negative to push particles out.
let to_cp = -pos;
```

and that comment is wrong for **all seven** control-point operators in the
corpus — every one names a point other than 0, across `birds`, `dust_motes_0`
and `fireflies`. `birds.json` attracts to points 1 and 2, whose offsets both
scenes override per instance:

| scene | system origin | `controlpoint1` | `controlpoint2` |
|---|---:|---:|---:|
| ex3 | 4063, 629 — off the right edge | 4119, 170 | 4091, 698 |
| ex4 | −154, 421 — off the left edge | 4185, 537 | 4190, −33 |

The origin is off-canvas *on purpose*: the flock is supposed to be dragged
across the frame, and attracting to the origin instead holds it where it
spawned — which is why `SIMULATE_LAYERS=3` on ex3 and `SIMULATE_LAYERS=8` on ex4
both dump a frame with exactly one distinct pixel value. Two other empty
particle layers checked at the same time were thought *correct*: ex3's `Snow storm` has
`starttime: 15` (wrongly: §4.39 shows it is a head start, not a delay) and ex4's `Plane` is one particle that has not flown in yet at
`t=10.026`.

So the order is: control points first, birds second, sheet animation third —
the sheet is already in place and waiting under the other two.

---

### 4.27 Why the birds were really missing

Fixing §4.26's control points changed nothing: both birds layers still dumped a
single pixel value, at `t` = 0.5, 2, 5, 10, 15 and 24 alike. A layer that is
empty at *every* time is not a layer that is being steered wrongly.

**A full system has to stop emitting, and ours never did.** `slot_particle`
gives slot `n mod maxcount` to the newest emission congruent to it, so a slot is
reused every `maxcount / rate` seconds no matter how long its occupant is meant
to live. `birds` asks for 100 a second, scaled to 80 by the instance's
`rate: 0.8`, into **30** slots holding particles for **25 s**:

| | asked | slots allow | slot reused every | oldest bird |
|---|---:|---:|---:|---:|
| before | 80/s | — | 0.375 s | 0.375 s |
| after | 80/s | 30 / 25 = 1.2/s | 25 s | ~25 s |

At 0.375 s old a bird has moved about 13 units and is still inside its 64-unit
emission sphere — which both scenes park off the canvas. The flock was never
drawn at all, at any time, in either scene. The cap is
`rate = min(asked, maxcount / lifetime)`, with the lifetime taken as the
midpoint of what `lifetimerandom` can roll, since emission is a property of the
system and runs before any particle is rolled.

**And the birds fly.** ex3's layer dump goes from 1 distinct pixel value to 39,
ex4's from 1 to 51: nine blobs each, 5–7 px across, spread along a path that
leaves each scene's authored origin in the right direction — ex3 right-to-left
from x 4063 under its mirrored `scale: -1`, ex4 left-to-right from x −154. The
blobs measure aspect 1.25–1.75, which is the 128x120 cell and not the 4.25:1
sheet, so this is also the first sight of §4.26's work.

**The seven-scene table does not move at all.** The cap binds only where an
emitter outruns its own slots, and in this corpus that is the birds alone — the
other forty-odd systems are already slower than `maxcount / lifetime`. A fix
that makes a missing layer appear and moves no other number is the shape you
want; it also means PSNR was never going to find this.

**One judgement call, recorded because the corpus does not settle it.** An
instance's `controlpoint1`..`controlpoint7` could be local offsets replacing the
preset's own, or scene coordinates. `linux-wallpaperengine` does not read the
field at all, so there is no second opinion. The two users pull in opposite
directions:

- read as **scene coordinates**, ex3's points land 55 and 75 units from a system
  origin at x 4063, well inside the halved thresholds, so the flock stays pinned
  off-canvas — and ex3's authored values look like canvas positions (x 4119,
  4091, against a 3840 canvas);
- read as **local offsets**, both scenes' points sit ~4100 units out, past every
  threshold, so the operators never fire and the birds fly on `movement` alone.

Local is what is implemented, because it is the like-for-like reading — the
override replaces `controlpoint.offset`, which is local — and because it is the
one under which the flock is visible in both scenes. It is unsatisfying that it
makes the authored points inert, so the alternative is worth revisiting with
either a WE capture of ex3 that shows where its birds actually are, or a
purpose-built scene with known control points.

---

### 4.28 Padded textures, and the measurement that found them

The first work on Linux (Hyprland, Mesa on Iris Xe). The §4.19 captures came
across from the Mac, and re-dumping the corpus here reproduces §4.22's table to
within 0.04 dB on every scene, so the two machines render the same frames. The
PSNR there is over **RGB**, not luma — only the luminance column is 709 luma.

**§4.25's block matcher, turned into a fit.** Instead of reading a field of
integer shifts, `fitwarp.py` fits the scale `(sx, sy)` about the frame centre
plus a translation that best moves our frame onto the capture. ex2, the control,
fits to identity. Three scenes do not:

| scene | fit | PSNR gain |
|---|---|---:|
| ex4 | `sx 1.0000, sy 1.0075`, ty +4 | +4.4 |
| ex5 | `sx 1.0150, sy 1.0097`, t (+4.5, +3.25) | +4.5 |

ex4's is a vertical-only stretch, zero at the top edge and +8 px at the
bottom, and 2176/2160 = 1.0074. `tex --info` then shows `bg` and `layer_01` are
DXT5 stored **3840x2176 for a 3840x2160 image**: the block padding is 16 rows
at the bottom, and `decode_rgba` handed back all 2176 of them, so the layer
rect squeezed padding and art together. ex5's character body is raw RGBA stored
3456x3264 for 3406x3250, and 3456/3406 = 1.0147 is its fitted `sx`. Across the
corpus, every padded *embedded* png/jpg (ex2, ex3, ex8) was already right, since
the embedded file carries its own size, while ex4, ex5 and ex6 carry padded raw
or DXT payloads — ex6 thirteen of them, including its 2000x1080 background
stored at 2016x1088.

**The fix is a crop in `decode_rgba`** to `image_width x image_height`, which is
the top-left of the stored texture, scaled per mip level. Puppets needed
checking first, because a mesh brings its own UVs: if they were in padded
texture space, cropping would break every puppet on a raw texture. They are in
image space. ex6's `cat2` has max u = 0.9724771 = 106/**109**, the image width
and not the 112 texture width, and `伞` has 0.94902 = 875/922. So the puppets
were sampling a padded texture at image-space UVs, the same squash, and the crop
fixes them too.

| scene | before | after | refit |
|---|---:|---:|---|
| ex4 Into the night | 24.33 | **28.78** | identity |
| ex5 听星·伊蕾娜 | 20.37 | **29.39** | identity |
| ex6 Rainy Day | 14.78 | 15.63 | identity |
| ex1, ex2, ex3, ex8 | — | unchanged to 0.01 | — |

**ex5's figure is under a corrected convention.** With the texture fixed, the
refit still found `sx 1.0037, sy 1.0002`, and 0.33088/0.32967 is exactly that:
the ratio between *covering* the 5824x3264 canvas onto 1920x1080 (scale by the
looser side, crop the other) and the non-uniform stretch the comparison had
been applying. So Wallpaper Engine covers a canvas that is not the display's
shape, which is what `desktop` already does (§14.6), and the stretch was an
error in the measurement, not in the renderer. The comparison now covers, which
is identical for every 16:9 scene. ex5 was 20.10 under the stretch; 20.37 is its
baseline under cover, and that is the column above.

This settles §4.22's ex4 and ex5 entries. ex4's "one layer ~12 canvas px too
low" was the bottom of a squashed layer, and ex5's registration residual was
the aspect convention plus the squash, not anything shared with ex3.

---

### 4.29 Effect buffers are sized by the layer, not the screen

§4.22's convention measures at `SIMULATE_SCALE=1`, the authored canvas, so that
a number does not depend on the machine. But the captures were rendered by
Wallpaper Engine at **1080p**, and since §4.18 our live renderer draws at the
display's size too, so the canvas convention never exercised the path a user
actually runs. Re-scoring every scene at the capture's own resolution
(`scale = 1080 / canvas height`) moves six of seven by at most ±0.6 dB, which is
resampling. **ex8 drops 1.8 dB** (21.69 → 19.90), with luminance moving the
same way on MAIN alone: 75.8 at scale 1, 71.0 at 0.5, 66.2 at 0.25.

The cause is a workshop `lens_flare_sun` on MAIN, whose fragment shader builds
its own coordinate frame in pixels:

```glsl
vec2 uv = v_TexCoord.xy / g_Texture0Resolution.y / u_Scale * 100 - 0.5;
```

and we filled `g_Texture0Resolution` with the size of the target the chain
actually renders into, which follows the display. So the flare was twice the
size at 1080p that it was at 4K. `linux-wallpaperengine` (§4.24) settles what the
value should be: `CImage` allocates a layer's ping-pong effect buffers at the
layer's authored **`size`**, independent of the screen and of the object's
`scale`, and the pass reports that. A chain now keeps rendering at our size but
*reports* WE's. Each prepared layer carries `texel_scale = 1 / (object scale ×
render scale)`, WE texels per pixel of ours, and every layer-derived texture in
the chain (slot 0, the pass's binds, `_rt_imageLayerComposite`) reports its
size multiplied by it. Mask and noise files report their own size, as before.

| scene | canvas before | canvas after | 1080p before | 1080p after |
|---|---:|---:|---:|---:|
| ex8 Matte Clouds | 21.69 | 21.59 | 19.90 | **21.66** |
| ex4 Into the night | 28.78 | 28.78 | 30.03 | 29.57 |
| others | — | ±0.01 | — | ±0.02 |

ex8 is now the same at both resolutions, which was the point. Its 0.1 dB at
canvas resolution is layer 30, scaled 3.06x, whose `blurprecise` now spreads by
WE's texels of its 1920x1080 buffer instead of ours of the 5877-wide rect.

**ex4's −0.46 dB at 1080p is not a counter-example**, though it looked like one.
All of it is layer 9, `Blur`, a composition layer running `blurprecise` at
`scale 0.4`: dropping it makes old and new agree to 0.03 dB. Reporting screen
texels for composition layers instead (their input is `_rt_FullFrameBuffer`,
which is screen-sized) recovers ex4 but costs ex8 0.6 dB through its POST
layer's edge-glow, so that rule is contradicted by the corpus. What ex4 is
really showing is the next item: a 0.5 px Gaussian over *our* finished frame
gains +0.51 on ex2, +0.44 on ex4, +0.46 on ex5 and +0.08 on ex8. **The captures
are uniformly softer than our frames**, and any change that softens one layer
by a sub-pixel amount scores for that reason alone. Where the softness comes
from was open, and the first suspect was right about part of it: we resized
layer textures with Lanczos3, where WE samples a mipmapped texture linearly on
the GPU. A triangle filter, which widens with the downscale much as trilinear
sampling does, improves every scene at 1080p and costs none:

| scene | 1080p Lanczos3 | 1080p Triangle | canvas Triangle |
|---|---:|---:|---:|
| ex1 | 25.59 | 25.81 | 25.22 |
| ex2 | 30.31 | 30.52 | 30.70 |
| ex3 | 16.95 | 17.10 | 16.76 |
| ex4 | 29.57 | 29.98 | 28.78 |
| ex5 | 28.77 | 28.98 | 29.39 |
| ex6 | 15.61 | 15.62 | 15.62 |
| ex8 | 21.66 | 21.67 | 21.60 |

A Gaussian lands within 0.07 dB of Triangle everywhere, so the result is limited
by softness in general rather than by one exact kernel, and Triangle is the one
with a reason behind it. It recovers about half of the +0.45 dB that blurring
the whole frame buys, so there is softness left elsewhere. Puppets are the next
place to look: `puppet::rasterize` samples the full-resolution texture
bilinearly with no mips, which aliases at any downscale.

---

### 4.30 The whole library, and the wallpapers that did not open at all

Seven captures measure seven scenes. The other kind of evidence is breadth: this
machine's Workshop folder holds 87 scene wallpapers, and dumping each once at
quarter scale shows which never render. **13 of 87 did not open at all**, which
is the largest possible distance from Wallpaper Engine, and they came down to
four causes:

| cause | wallpapers | now |
|---|---:|---|
| a packaged solid-layer model, `{"solidlayer": true}` over the engine's `materials/util/solidlayer_instance*.json` | 7 | drawn |
| a **video texture**: `.tex` flag 32, whose payload is an mp4 | 3 | played |
| an image layer's load error aborting the whole scene | (all of the above) | layer skipped instead |
| `null` where a number is expected in scene JSON | 1 | open |
| a perspective (3D) scene | 1 | drawn by `simulate` (§4.40) |

**Video textures** (`scene/video.rs`) are read from memory through libav
(`StreamIo`, no temp file), converted by a `scale,format=rgba` filter graph at
the layer's own size, and looped against `g_Time`. The live simulator decodes on
the frame clock and re-uploads only when the video's frame changes. A still
takes the first frame. On an exported 8.1 s clip, `t = 16.2` lands on pts 0
exactly, and every frame is handed out once. `tex` now writes a video texture
out as `.mp4`.

The same survey lists what still breaks *inside* scenes that open. Most of it
is effect chains failing to compile. `Simple_Audio_Bars` assigns to the
read-only varying `v_TexCoord`, another workshop shader relies on an implicit
float-to-int conversion, one uses a `[` the GLSL front end rejects, and
`blur_combine` includes `common_composite.h`, which the shim does not provide.
Each of these drops a whole layer's effects, and they are the next thing to
work through.

---

### 4.31 What broke inside the scenes that open

§4.30's survey also lists what each opening scene still loses: layers whose
effect chain will not compile and puppets that fall back to a flat texture.
Four fixes, each found by grouping those reasons across the 87 scenes. The
captured corpus is unchanged by all four, because none of its seven scenes hit
them. That is also why the library, not the corpus, was the place to look.

| fix | measured on the library |
|---|---|
| writable shader inputs | dropped effect chains 105 → 61 |
| `common_composite.h` in the shim | 10 `blur_combine` chains compile |
| identity effect matrices, resting parallax | 11 `depthparallax` wallpapers stop blanking |
| every MDLV version | puppets parsed 82 → 103 of 113 |

**Writable inputs.** HLSL treats a shader's inputs as locals, and workshop
shaders assign to `v_TexCoord` or pass it as an `inout` argument. GLSL rejects
both. The input keeps its name, since the linker matches stages by it, and
every use is renamed to a global copied from it at the top of `main`, through
a macro defined beside the declaration so that an input inside `#if` is copied
exactly when it exists.

**Header annotations bind.** `blur_combine` includes `common_composite.h`, whose
uniforms are annotated in the *header* (`g_CompositeColor`, default white).
Annotations were parsed from a pass's own source only, so that colour would
have been GL's zero and every such blur black. The parse now follows
`#include`s into the shim.

**Effect matrices.** `depthparallax` normalises a direction taken from
`g_EffectTextureProjectionMatrixInverse`. Unset, that matrix is zero, the
direction is NaN, and so is every coordinate in the pass. The layer comes out
as a flat wash; in Syndra (3302432630) the character was simply missing.
An effect pass draws in its own texture space, so these matrices are the
identity. With the cursor at rest (`g_ParallaxPosition` = centre) the effect
is then exactly the identity too, as it is in Wallpaper Engine.

**MDLV versions.** The containers differ only in how many words sit between
the material path and the vertex format word: none in 0013 (which writes the
word as zero), one in 0016, seven from 0017 on, where they are a flag and a
bounding box. The word's high half `0x0180` means skinned; unskinned vertices
are 20 bytes unlit and 48 lit. Every model that parses skins to its exact rest
mesh at t = 0, and characters that were flat textures (2B in 3018516781, the
sword dragon in 3233141951) now move and still match their previews.

What the survey still lists, largest first: 44 text layers (a script that
produces nothing, an empty box, a placeholder value), 50 keyframe-animated
non-puppet objects in a single wallpaper, and a tail of HLSL-isms, namely
`rotateVec2` on a `vec4`, `mix(vec4, vec3, float)`, float-to-int, `log10`.

---

### 4.32 Native Wallpaper Engine under Proton, as a moving reference

§4.12 and §4.19 measured against single frames from a Windows box. Wallpaper
Engine also runs under Proton on this Linux machine, which turns the reference
into lossless video at any size, on demand, for any Workshop item.

**Getting it to run.** Three things, each a hard failure until found:
`launcher.exe` must run once, because it installs `distribution/` into the
install root, and run from `distribution/` directly WE cannot find `assets/`
(flat grey, or a V8 `ToLocalChecked` crash in `scenescript64` on a scripted
scene); the first-run welcome dialog is CEF and CEF crashes under Wine, so
`config.json` needs `hasshownwelcomedialog: true`; and Proton 11, not 9. The
UI never has to open: `wallpaper64.exe -control openWallpaper -file …
-playInWindow` is the whole interface. `tools/we_capture.py` does the rest: a
headless Hyprland output at the canvas's own size fitted in 1080p (aspect kept), a
named workspace declared before the output exists so it never claims a numbered
one, `wf-recorder` at 45 fps and x264 crf 18 (~50 MB a clip, against ~1 GB for
lossless 4K; `--crf 0 --max 3840x2160` brings that back), and `hyprctl reload`
on exit. `tools/we_compare.py`
renders `simulate` frames on a `g_Time` grid with WE's stock assets
(`WE_ASSETS`), aligns them, and writes tile PSNR, a map of tiles that animate in
one renderer only, and the worst tiles side by side.

**Timing.** WE's `g_Time` starts ~40 ms before its first presented frame, and a
heavy 4K scene draws at ~30 fps into the 60 Hz capture, so each frame is scored
against the best capture frame within ±100 ms. Pinned that way the best offset
is flat across a clip: no animation-speed mismatch in any scene measured.

**Parallax needs the cursor.** Wine reads the pointer from XWayland, which only
updates it while the pointer is over an X window. The capture tool parks the
real cursor on WE's window centre for 0.15 s on parallax scenes and WE keeps
that position. This is the second capture §4.25 asked for: with the cursor
centred ex3's vertical offsets vanish (they were mouse-driven), and the
horizontal ones stay — left buildings +21 px, centre −48, right buildings −87 at
4K, steady from t = 1 s on. The per-layer displacement is static and real.

**The whole library.** 87 scenes: 66 more captured at 1080p45, of which 8
crash WE itself under Wine partway through (an access-violation dialog:
2992022633, 3326873240, 3448877775, 3460097090, 3470764447, 3483456356,
3689822347, 3749558337) and are left out. 78 compared. A headless `export` of
every scene (`--resolution 640x360`) is the cheap companion: it reports every
effect chain that failed to build, which is where most of the big losses were.

**Fixed by it**, each measured on these captures (dB, mean over 10 s unless a
time is given):

| fix | evidence |
|---|---|
| a puppet chain's `previous` bind followed the prepare-time rest pose | ex2 pendant 20–22 → 31 dB median |
| RG88 decoded as grey+alpha; WE samples `(R, G, 0, 1)` | ex2 shake: WE-only motion tiles 21 → 7; 124-texture survey, all flow maps |
| puppet vertices placed by UV fit instead of model position | ex6 15.8 → 20.3 dB, 3450697231 11.5 → 15.3 |
| user-bound values baked from `scene.json`, not resolved from `project.json` | 2932157836 23.4 → 36.1, 2978198116 +1.3, ex4 +0.5, ex5 +0.4; 29 of 87 scenes disagreed on 816 values |
| a hidden parent did not hide its children | 3450697231's media widget and Rainy Day's clock/date gone, as in WE |
| particle sprite scaled by `scale.x` on both axes; WE applies the object scale after building the quad | 1195626192 26.95 → 27.80, WE-free motion tiles 43 → 0; 2549887469 +1.0; 208 of 596 systems scale unequally |
| a trailing comma in WE's own `fluidsimulation/effect.json` | 2967697841 14.5 → 30.6 at t=5 |
| HLSL-only forms retried after a failed compile (bare `g_TextureNResolution`, runtime local `const`, `mix(vec4, vec3)`, `int *= float`, bool as a number), with conditionals resolved first by `glsl-lang-pp` | chain skips across the library 27 → 8; 2772653062 21.4 → 32.4, 2582765611 17.2 → 26.1, 3287715210 16.1 → 18.4 |
| `rotateVec2(vec4, …)`, which HLSL truncates | 3450697231's sword chain compiles |
| stock textures/materials a pass names but the package never shipped | 3028090166 21.8 → 27.6 at t=3, 2994243715 27.3 → 31.2 |
| a varying the fragment reads past its declared width (`water_caustics`'s `.zw` of a `vec2`) | 3484246124 26.8 → 28.5 at t=3 (export) |
| puppet vertex format 14, and a clip record behind a block of its own (not the fixed 35 bytes) | 3490034653's 人物1 and 3022080536's 主体 warp again |
| `export` drew every layer unrolled | 3490034653's still 8.4 → 16.3 (letterbox bars rolled a quarter turn off-canvas) |
| `_rt_imageLayerComposite_<id>` naming *another*, usually hidden, layer was bound to the chain's own base | 3640882040 6.9 → 12.9 at t=4 (its character), 3113287126 21.8 → 25.7 |
| a composition layer clipped to the canvas re-mapped its effect's texture coordinates | ex4's clouds drifted over the opaque sky patch its moon is painted on (a dark box, −21 levels); now within a level of WE; ex4 30.9 → 34.6 at t=6 |
| an RG88 *sprite* read as two colour channels (df393aa); WE's particle shader reads it as grey+alpha | Magic-Hat's magic circle drew as hard squares, 19.9 → 23.3 at t=5; 2549887469 +2.1 |
| WE's own `util/noise`/`util/clouds_256` replaced by our synthesized stand-in; repeating textures without mipmaps | now read from the install and mipmapped |

A full re-run with the chain fixes in (before the last four rows) moved the
78-scene mean from 23.6 to 24.2 dB; the only scene more than 0.3 dB worse is
3497488774, which now draws its character where it used to draw a grey box
that happened to resemble WE's notes panel.

**Where the library sits** before the chain fixes above (mean PSNR, 78
scenes): mean 23.6; 25 below 20 dB, 39 between 20 and 30, 14 above 30. The
worst, and why, from their `motion.png`/`worst.png`:

| scene | dB | cause |
|---|---|---|
| 3438699689 | 5.9 | frame entirely black: every layer's alpha/visibility is a script (`shared.kj`) |
| 3640882040 | 6.4 | the character is drawn through a `composelayer` + `blend`, which renders nothing here |
| 3497488774 | 10.3 | WE shows a first-run notes panel; the clock is a script frozen at "12:34" |
| 3340707146, 2911866381, 2925278995, 3088099655 | 10–17 | day/night chosen by scripts reading `engine.timeOfDay`; WE was captured in the afternoon |
| 3233141951, 3219908811, 3308867900 | 12–16 | scripted layers throughout (`thisLayer`, `shared`, sway/parallax helpers) |
| 3047405322 | 16.6 | a scene `light` (point light, `genericimage3` with a normal map) with audio-scripted intensity |
| 3287715210, 3291326967, ex8 | 15–23 | `bloom` + `hdr` on — the HDR bloom path is the next thing to check |
| 3307673833, 3308867900 | 16–20 | scattered motion only in ours, in dark areas: sparkle particles brighter or denser than WE's |

**SceneScript and keyframe tracks, done** (`scene/scripting.rs`, `scripting.js`;
`simulate` only — `export` still freezes every driven value). One QuickJS context
per scene; each script wrapped in its own function; init for all, then
applyUserProperties for all, then update every frame; layer fields, effect
uniforms, particle instance overrides and text all driven, tracks played over
the scripts' state. 1774 of 1814 library scripts load and run (`info` reports
it per scene). Measured at t=4 against the capture: White Oak 13.1 → 35.4 dB,
3438699689 6.3 → 20.0, 3479521040 +2.3, 2925278995 +1.7, 3465215190 +1.5; no
scripted scene regressed but SandBlack (−0.8), whose unnamed post-layer
Brightness track (−1 → +1 over 4 s) WE visibly does not play — named tracks
(3438699689's `b11`, `ll`) it does. What decides that is open.

Found along the way, not yet fixed: text is fitted to its box where WE uses
`pointsize` (SandBlack's and 3640882040's clocks come out smaller); and with
`cameraparallax` on, WE draws 3233141951 about 1.2x larger than we do, which
may be a parallax overscan zoom — and if so, the same thing as ex3's static
per-layer offsets (§4.25).

**Open, in order of payoff** (as of 2026-09-30):

1. **Performance** — §14.7, done as of 2026-10-01: 82 of 86 at 60 fps at
   2560x1600, ahead of WE on the same GPU; ex8 and three others are GPU-bound.
2. **Camera parallax / overscan.** Parallax at rest is done (§4.33): it was ex3's
   static per-layer offsets, and +7 dB on the three Windows parallax scenes.
   Still open: the live cursor and its smoothing (`cameraparallaxdelay`), for
   `desktop`. Also open: whether 3233141951's ~1.2x is the same thing, since a
   frame of pushed-out layers can read as a zoom. Re-score it on Linux first.
   Camera shake is done (§4.35), measured on native WE: two sine waves, and
   3689822347 went from 20.3 to 27.3 dB. Re-score ex8 with it on Linux. ex8's
   −10..+24 px vertical range was read against a reference that may not have
   been at rest, and its zoom of 1.03 may change the gain.
3. **Text size.** We fitted text to its box; WE uses `pointsize`. Clocks came out
   smaller (SandBlack, 3640882040). Measured on native WE (2026-11-28, a 4K
   lossless capture of 3326873240, so canvas px = capture px; world scale is the
   product of `scale` up the parent chain):

   | layer | font | pt | world scale | WE ink (canvas px) | line height / pt | em / pt |
   |---|---|---|---|---|---|---|
   | clock "23:27" | spincycle_3d_ot | 119.153 | 0.17217 | 209x50 | 3.72 / 3.78 | 3.72 / 3.78 |
   | date "28 NOV 2026" | Quicksand-Bold | 78.724 | 0.11052 | 191x21 | 3.87 / 3.91 | 3.32 / 3.35 |
   | weekday "S A T U R D A Y" | Alcubierre | 45.726 | 0.52190 | 612x68 | 3.68 / 4.03 | 3.68 / 4.03 |

   (each pair: from ink width / from ink height; line height = hhea ascent +
   descent, which is what ab_glyph's `PxScale` sets.) So glyphs follow
   `pointsize` with line height ≈ 3.9 × pt in layer units, ±4 % over three
   fonts, where a fixed em per point spreads 19 %. The box does not size or clip
   them: the weekday draws 3.5x wider than its 353x287 box, and the wallpaper's
   own "time/date/week display size" sliders are bound to `pointsize` only.
   The fitted version shrinks that weekday into its stale box, where it is
   invisible.

   **Done (2026-11-29)** as planned: `PxScale` = 3.9 × pt × world scale ×
   canvas scale per axis; each line aligned in the box less `padding` by
   `horizontalalign`, the block by `verticalalign`; the raster is the union of
   box and ink, so `simulate` moves the rect when a script's string changes, and
   a mirrored layer mirrors about the box's centre. ex8 holds: its watermark draws
   within a few pixels of the fitted one. The corpus's untouched boxes explain
   why: every one is `lines × ~155 + 2 × padding` units at 32 pt (ex8's watermark
   376 = 2 × 156 + 64, ex6's clock 219 = 155 + 64, its VHS date 576 = 2 × 160 +
   256), i.e. WE sized each box to its text when the layer was made, so fitting
   and `pointsize` agree until the author changes one of them. Where they did not
   agree in the corpus, fitting was the wrong one: ex6's VHS date filled its
   128-unit padding and ran off the sign's left edge; it now sits inside it.
   The constant then moved (§4.34). All three layers measured scale with audio,
   so silent WE draws them at their scripts' minimum, not the published scale.
   Read that way, the em agrees across fonts (4.17 × pt) where line height does
   not. ex8's watermark was checked at 3.9 × line height, and the em constant
   makes most fonts a little larger, so it needs another look on Linux. Still
   to do as well: re-score SandBlack and 3640882040.
4. **Puppet effects run in texture space, before the warp.** A puppet with
   effects has its chain run over our CPU-warped, padded image, so masks miss
   (ex2's irises lose the purple `shine`/`godrays`). Dropping the pad fixed the
   masks but clipped ex2's pendant, which WE does not clip. WE's order: chain over
   the flat texture, then the skinned mesh samples its result — a GPU mesh pass.
5. **Which keyframe tracks WE plays.** SandBlack's unnamed post-layer Brightness
   track (−1 → +1 over 4 s) visibly does not play in WE; named ones (3438699689's
   `b11`, `ll`) do. Until that is understood SandBlack is 0.8 dB worse with tracks.
6. **Script gaps** (40 of 1814 fail, `info` lists them): the Noeru script library
   needs real texture-animation frame counts; layers other scripts create at
   runtime (`thisScene.createLayer` returns null); one script is written against a
   non-WE `scene.on`; one is obfuscated. Cursor and media events never fire. Text
   layers whose *first* script run yields nothing are dropped at load and never
   revived. `export` freezes every scripted/animated value.
7. **Magic-Hat's glyph** sits in a different place from WE's (WE: blue glows both
   sides behind her); HDR+bloom scenes (3287715210, 3291326967, ex8) score low;
   scene lights (3 scenes, 3047405322); ex3's two building layers (§4.25).
8. **Captures that crash WE** under Wine (8 scenes, listed above) have no
   reference; 3749558337's `audio_yuan` shader does not compile (WE crashes on it
   too). Native WE on Windows plays all eight; all are captured and scored
   (below, and §4.33 for the three with `cameraparallax`).

**Native WE on Windows** (2026-11-28, WE 2.8.42). `tools/we_capture_win.py` is
`we_capture.py`'s counterpart: WE's `-playInWindow` pop-out, recorded alone
through Windows Graphics Capture (ffmpeg's `gfxcapture`, ffmpeg 8+), so a window
in front of it is not in the clip; same output shape, under
`papers/_we_captures/windows_1080p/`. Three things differ from Wine:

- `-borderless` keeps the outer size of a *framed* window of the requested
  client area: 1920x1080 draws into 1936x1119 (aspect 1.730). The tool asks for
  the size less `AdjustWindowRectEx`'s frame.
- The pop-out is only shown once WE has drawn into it, so a recording can never
  start before the first frame. Each wallpaper gets a fresh WE on a lead-in
  (WE's own `beach`), the recording starts, the window is switched to the
  wallpaper; WE blanks it while loading (1.2–1.7 s for the five) and the clip is
  trimmed to that black and what follows — the shape a Proton clip has.
- Whether WE restarts `g_Time` on that switch is assumed, not yet measured: the
  first `we_compare.py` run on these clips settles it (a clock carried over
  shows as a lag).

Captured: 2992022633, 3326873240, 3460097090 (1080x1080), 3470764447,
3749558337. 3326873240 and 3470764447 raise their author's own notice panel
("壁纸作者有话说") a few seconds in, as 3497488774 does.

**Scored** (`we_compare.py`, 0–10 s by 0.5, our renderer on Windows/WGL). WE's
`g_Time` does restart at the switch: 2992022633's lag is a steady +55..+77 ms.
The pop-out plays the project's defaults, not the per-monitor overrides WE keeps
under `wproperties` in its `config.json` (3326873240's notice panel shows there
though the override hides it), so the clips compare like for like.

| scene | dB | what is left |
|---|---|---|
| 2992022633 | 38.7 | — |
| 3460097090 | 27.5 | 5 tiles move only in WE |
| 3470764447 | 11.1 → 25.4 | notice panel's fade; text sizes |
| 3326873240 | 11.5 → 22.5 | same; WE's "SATURDAY" and date are large, ours tiny or missing (item 3) |
| 3749558337 | 21.1 | 73 tiles move only in WE (`audio_yuan`, item 8) |

The two day/night scenes picked their video layer by a script that calls
`getVideoTexture().pause()` on every layer it hides; ours returned null, the
script threw on its first update, and the published *morning* layer stayed up
in a night capture. Image layers now get a stand-in (play/pause do nothing:
our videos always play).

**How to measure a change** (what this work settled on):

- One frame: `tools/we_compare.py <wallpaper> <clip> --times 5:5:1` renders ours
  hidden, aligns to the capture (±100 ms), and reports PSNR; `--binary` runs any
  other build, so build the baseline with `git stash; CARGO_TARGET_DIR=<scratch>
  cargo build --release; git stash pop` and compare the two on the same frames.
  Never rebuild `target/release` while a background batch is using it; copy the
  binary and point the batch at the copy.
- A library sweep: `we_compare.py` per clip (~1 min each at 1080p, ~80 min for
  all), then compare `report.json` means against the previous run's.
- What failed to build: `export --resolution 640x360` over every scene is
  headless and lists every skipped chain (`effect chain skipped (…)`); `info`
  lists script failures.
- Which layer: `SIMULATE_LAYERS=0-N` dumps a prefix of the stack (bisect a bad
  frame), `SIMULATE_LAYERS=all` prints the roster; `SIMULATE_TRACE=1` prints
  scripted values, uniforms and pass targets.
- A shader that fails: dump its preprocessed source and run `glslangValidator
  -S frag` on it for the exact line; the driver's line numbers count injected
  defines.
- Any `simulate` dump opens a window; hide it with a Hyprland windowrule on the
  scene's title (`workspace special:wecompare silent`) and `hyprctl reload`
  afterwards, as `we_compare.py` does.

### 4.33 Camera parallax, measured on native WE

The three `cameraparallax` scenes that crash WE under Wine (3448877775,
3483456356, 3689822347) captured on Windows on 2026-11-29 with the cursor held
at the pop-out's centre (`we_capture_win.py` now parks it there for parallax
scenes and puts it back afterwards). They scored 17.7, 18.5 and 13.3 dB: no
global zoom (a scale-about-centre fit peaks at 0.997–1.002), but whole layers
displaced by up to 150 px, each by a constant.

**What settled it**: three more 5 s captures of 3483456356, with the cursor
parked at (0.1, 0.1) and at (0.9, 0.9) of the window, and with parallax turned
off (a copy of the wallpaper with its `bbrmouseparallax` setting defaulted to
false). Shift fields between them (`papers/_we_captures/cursor_*`,
`noparallax/`):

- **Parallax off, WE matches our placement.** Every region is within 1–2 px,
  except the girl, a video layer, whose frame timing makes its shift noise.
- **Parallax on with the cursor centred moves layers anyway.** The offset is
  already there on WE's first frame and stays constant, so it is static, not
  smoothing settling.
- **Moving the cursor moves each layer** along the cursor's direction, in
  pixels (x and y in the ratio 1920:1080).

One formula, with no fitted constant, reproduces all of it to the pixel:

```
focus  = centre + cameraparallaxmouseinfluence * (cursor - centre)    // canvas units
origin = origin + cameraparallaxamount * parallaxDepth * (origin - focus)   // per axis, root objects only
```

| layer (3483456356, amount 0.15) | depth | predicted (1080p px) | WE, centred cursor |
|---|---:|---|---|
| 后花丛1 | −0.57 | −35.7, +18.3 | −35, +18 |
| 后花丛2 | −0.41 | −43.2, +23.2 | −43, +23 |
| 底部花 | −0.55 | −1.3, −33.0 | −1, −33 |
| 前花丛2 | 0.30 | −29.3, −11.0 | −30, −11 |
| 前花丛 (child of 169) | 0.52 | −66.0, −2.9 (root 169's origin) | −64, −6 |

The cursor term matches as well. At (0.1, 0.1) with influence 0.3 it predicts
前花丛 +18, +10 and 底部花 −19, −11, and WE measures exactly those.

**Only roots move.** A child rides along with its root's offset, and its own
depth is ignored:

- 前花丛 predicted from its *own* world origin would sit 47 px off, not 66.
- The vinyl widget's layers carry depth (0, 0.5) under a depth-0 root. The
  own-depth reading would move them 28 px; WE leaves them still.

So the focus is not the cursor. WE pushes layers away from the focus point,
scaled by depth. At rest, an off-centre layer is displaced anyway. §4.24's
`linux-wallpaperengine` formula, `(parallaxDepth + amount) * displacement`, is
zero at rest and is wrong about that. This is also what §4.25 parked on ex3:
amount 0.1, depth −0.35 predicts its two building layers at +27 and −26.5 px
relative to the background, against the measured +25 and −28. That is "a
per-layer displacement with no attribute to hang it on": the attribute is
`origin` itself.

Implemented as `compose::Parallax`, with the focus at the centre, the rest
state, on every resolution of the parent chain (`export` and `simulate` alike).
The live cursor is not wired: `simulate`'s window is the §14 daemon's business,
and WE also smooths toward the cursor (`cameraparallaxdelay`). An object with no
`parallaxDepth` is taken as depth 0. Nothing here contradicts that; scripts are
still handed `[1, 1]`, unmeasured.

| scene | before | after | what is left |
|---|---:|---:|---|
| 3483456356 | 18.5 | 25.9 | the girl's video timing |
| 3448877775 | 17.7 | 25.5 | a swaying curtain's phase, audio bars, text size (item 3) |
| 3689822347 | 13.3 | 20.1 | camera shake, done in §4.35 (27.3) |

### 4.34 Text from `pointsize`, audio in the reference, and roll's sign

**Captures must be silent.** The first Windows clips were recorded while the
machine played audio, and WE hears it: 3326873240's text layers scale with an
audio script (`initialValue * (smoothValue * (max − min) + min)`), so WE drew
them 1.14–1.29x larger than in a later, silent 4K capture.

WE does apply a bare number returned for a vector `scale`. An unpacked copy of
3326873240 with the weekday script's min and max both pinned to 0.5 drew SUNDAY
at half size. Our host already spreads such a number over the vector.

`we_capture_win.py` now sets WE's `audioinputvolume` to 0 while it records,
restored with the rest of `config.json`; `--audio` keeps it. A muted 1080p
capture matches the silent 4K one exactly. All eight Windows clips were
re-recorded muted (the earlier ones are kept in `windows_1080p_audio/`).
Proton clips may have the same problem, wherever the Linux machine had audio
playing.

**Text size.** Re-reading open item 3's 4K measurements with each layer at its
script's silent minimum (clock and weekday 0.9, date 0.8):

| layer | line height / pt | em / pt |
|---|---|---|
| clock, `spincycle_3d` | 4.13–4.20 | 4.13–4.20 |
| date, Quicksand-Bold | 4.84–4.89 | 4.15–4.19 |
| weekday, Alcubierre | 4.09–4.48 | 4.09–4.48 |

The em agrees across fonts, where line height does not. The earlier "line
height ≈ 3.9 × pt" fitted the published scales, which WE never draws in silence.

`text::draw` (item 3's layout, written on the other machine) now takes its
size from the em: 4.17 × `pointsize` × world scale × canvas scale. The weekday
that fitting had shrunk to nothing is back at WE's size, as is the date, in
3326873240, 3470764447 and 3483456356 alike.

One risk in that layout: its raster is the union of box and ink, so `simulate`
moves and resizes the rect whenever a script changes the string. An effect
chain is compiled at its layer's first size, though, and several clock layers
carry one. This has not shown up in any comparison yet. If a chained clock ever
stretches, keeping the first raster's size and growing it evenly about the
anchor (with some slack) avoids it; that version was written and scored here
the same, to within 0.02 dB.

**Roll was mirrored.** 3470764447's text group is scripted to −15°. WE leans
it clockwise; we leaned it counter-clockwise. Two separate faults:

- **Sign.** The compositor (`COMPOSITE_VERTEX`) and the CPU `rolled` rotated
  in y-down pixels with y-up formulas. Particles were already right: they
  rotate in y-up space and flip after.
- **Children.** `anchors_from` added roll down the chain but never turned a
  child's *offset* by its parent's roll, so a rotated group's layers each
  turned in place instead of along the tilt.

Nothing had checked roll's direction before: §4.30's bars are a quarter turn,
which looks the same either way. ex8's layer 30 (0.103 rad) now turns the other
way and needs a look on Linux.

Whole-frame scores on the muted clips, before (parallax only) and after both
changes. Text is a small share of any frame; the gain is that the weekday and
date are there at all.

| scene | before | after |
|---|---:|---:|
| 2992022633 | 38.75 | 38.81 |
| 3326873240 | 22.75 | 22.68 |
| 3460097090 | 27.51 | 27.51 |
| 3470764447 | 24.30 | 24.75 |
| 3749558337 | 22.29 | 22.30 |
| 3448877775 | 25.53 | 25.52 |
| 3483456356 | 27.79 | 27.96 |
| 3689822347 | 20.30 | 20.30 |

3326873240's −0.07 comes from WE's text being heavier: its strokes are bolder than
ab_glyph's, so a larger string costs a little more where they differ. Its sizes
and positions now match. 3470764447's "At night"/"深夜"/fps, which seemed to be
missing, were the roll fault: they sit under the −15° group and had been
swung off to the wrong place. They now land where WE's do, tilted the same way.

**Text ignores `brightness`.** WE's `font.frag` writes `g_Color4.rgb` and has no
`g_Brightness`, unlike `genericimage2.frag` (`color.rgb *= g_Brightness`).
3483456356 tints its date, weekday and clock (0.384, 0.596, 0.753) at
brightness 5.5–6.2. Multiplied out, that clamped to white; WE's glyph cores
are (97, 152, 194), the colour itself. Dropping brightness from `text::tint`:
3483456356 27.96 → 28.35 dB. Every other text layer with brightness ≠ 1 in
these scenes is white, so it changes nothing else.

### 4.35 Camera shake, measured on native WE

`linux-wallpaperengine` parses the shake settings and never applies them, so
this is fitted from captures alone. Eight scenes in this machine's 153-item
library turn shake on, with amplitude 0.19–1.0, speed 0.6–1.26 and roughness
0–1.

**The rig.** 2992022633 is a still-camera scene that matches WE at 38.8 dB.
Unpacked copies of it, with only `general.camerashake*` changed, were each
recorded for 30 s, muted, alongside a copy without shake. Phase correlation of
each frame against the shake-free clip at the same `g_Time` gives the whole
frame's offset to sub-pixel. The shake-free clip against itself reads exactly 0.

| amplitude | speed | roughness | ω across | ω up | A (1080p px) | fit rms |
|---|---|---|---|---|---|---|
| 0.5 | 0.6 | 0 | 0.3625 | 0.4800 | 5.41 / 5.47 | 0.42 / 0.26 |
| 0.5 | 0.6 | 0 (repeat) | 0.3605 | 0.4800 | 5.43 / 5.46 | 0.31 / 0.24 |
| 0.5 | 0.6 | 1 | 0.3610 | 0.4800 | 5.40 / 5.47 | 0.34 / 0.25 |
| 1.0 | 0.6 | 0 | 0.3595 | 0.4800 | 10.72 / 10.72 | 0.26 / 0.21 |
| 0.5 | 1.2 | 0 | 1.4395 | 1.9200 | 5.43 / 5.46 | 0.28 / 0.23 |
| 1.0 | 1.0 | 0 (square canvas, 3460097090) | 1.0000 | 1.3330 | 10.71 / 10.69 | 0.23 / 0.21 |

So the frame moves by `(−A·cos(speed²·t), −A·sin(4⁄3·speed²·t))` in y-up scene
units, from WE's first frame. Each run is the same to half a pixel.

- **Amplitude:** `A` is `camerashakeamplitude` × 1 % of the canvas height. The
  16:9 and the square canvas agree on height; read against width they would
  differ, 0.57 % against 0.99 %.
- **Roughness:** 0 and 1 draw the same path.
- **Edges:** what the camera uncovers is the scene's clear colour, a uniform
  0.7 grey in 2992022633. WE does not zoom to hide it.

**With parallax on**, each root layer shakes by `1 + amount × depth` times the
camera. The parallax focus moves with the camera, so the push from §4.33 adds
to the shake. On 3689822347 (amount 0.21) the main image (depth 1.21, 1.10)
measured 1.23x and the pole (0.58, 0.54) 1.11x; the model predicts 1.25/1.23
and 1.12/1.11. A copy with parallax off follows the plain law to within a
pixel. The earlier "−6..+21 px over ~5 s" (§4.33) was a reference frame that
was not at rest, not the shake.

Implemented in `simulate` only, as `compose::Shake` plus `compose::camera_gains`:

- **Image layers:** the rect moves in `placement`.
- **Particle systems:** the emitter moves, so particles drawn straight onto the
  frame move too.

`export` stays at rest, like every other animated value. Against the muted
clip, 3689822347 went from 20.30 to 27.26 dB, and "tiles moving only in WE"
from 54 to 0. The residual offset of its main layer is now under 1 px, where
before it was up to 7 px.

### 4.36 Alpha squared, and the frame before the first update

Both turned up in 3326873240, the lowest of the Windows scenes (22.7 dB).

**Fading layers were drawn at alpha squared.** The compositor scaled `.rgb`
and `.a` by the layer's alpha (`src *= u_Alpha`) and then blended with
`SRC_ALPHA`, so a straight-alpha layer landed at α². The author's notice panel
holds an alpha track at 0.85, over an opaque white texture (median alpha 255).
On paper pixels WE measured 0.86 at the key; we measured 0.72, which is 0.85².
A premultiplied source (the particle target) is the only one that should scale
both; straight sources now scale `.a` alone. This reaches every faded or
script-dimmed layer.

**The first frame ran no script.** `step_scripts` stepped while `clock < time`,
which at t = 0 is never, so frame 0 kept the published values: 3326873240's
daytime layer and no clock. WE's first frame already shows the night layer
and every string. The first step now always runs. Frame 0 went from 10.9 to
24.9 dB.

| scene | before | after |
|---|---:|---:|
| 3326873240 | 22.68 | 25.33 |
| 3470764447 | 24.75 | 27.51 |
| 3483456356 | 28.35 | 28.72 |
| 3448877775 | 25.52 | 25.83 |
| 2992022633 | 38.81 | 38.84 |
| 3460097090, 3749558337, 3689822347 | — | unchanged |

**Not done: keyframe curves.** The panel's hold is not flat in WE. It rises
from 0.86 to about 0.93 mid-way and back to 0.885, about the keys' stored handle
height (`y` 0.085). Its 26-frame fade-in eases, roughly a smoothstep. We
interpolate linearly. The handles are flagged `"magic": true`, and their `x`
values (0.54–1) did not fit a plain cubic Bézier read as a fraction of the
segment. Pinning that down needs a still scene with one keyed layer and varied
handles, recorded like §4.35's shake rig.

This clip also reports a lag pinned at −89..−100 ms, the edge of
`we_compare`'s ±100 ms search, where the other clips sit at +55..+77 ms. Its
first-frame detection may be a few frames late. Worth checking before reading
its timing too closely.

---

### 4.37 Ten wallpapers reported as wrong (2026-10-02)

A user list of seven scenes that "look very wrong" and three "missing effects", each compared against its
Proton capture (`we_compare`'s single-frame helpers, t = 3 s and 6 s). Eight renderer fixes came out of it;
a sweep of every captured scene against the previous build moved 23 frame pairs up (by as much as +12 dB),
4 down (at most −0.64 dB) and left 105 within ±0.3 dB.

| fix | evidence |
|---|---|
| `g_TexelSize` bound (one texel of `g_Texture0`; the canvas's since §4.39) | `bokeh_blur` divided by it: 3498185307 16.4 → 26.9, 3358871872 11.5 → 22.9, 3375392695 20.3 → 32.5 |
| puppets skin against the stored bind matrices, with euler X/Y as axis flips | 3340796436's girl, cut into pieces and moved after binding, 21.9 → 24.3; 3490034653's halo (bound turned π about X) stays put |
| `attachment` hangs a child from an `MDAT0001` point | 3492627662's hair and hand, 13.4 → 16.9 |
| a rolled composition layer copies its rolled rect | 3308867900's `飘动` layers drew rotated slabs of the frame, 15.9 → 20.1 |
| `"shape": "quad"` is a canvas-sized transparent layer, added | WE's light shafts: Moonlight 24.0 → 26.3 at t=3; additive beat "over" in 5 of 6 frames |
| sampler defaults that are files are read | `lightshafts`' `gradient/gradient_iridescent` was black, so its rays darkened |
| `#if` comments are not conditions; HLSL `[loop]`-style attributes dropped | 3749558337's `clipping_mask` and `audio_yuan` compile; the audio ring's white square is gone |

The canvas-sized shape quad is inferred, not read: 3684118271's pair sits at the canvas centre turned a
quarter turn with one axis scaled 1.545, and 2160 × 1.545 is its 3324-wide canvas to 0.4 %.

**Still open, per scene** (planned in §15):

- 3497488774 (白影轻扬): 26 scripts fail, nearly all in its Noeru Script Library, which drives puppet clips
  through `getAnimation()` — `frameCount`, `setFrame`, frame and ended callbacks — that the host stubs
  (`frameCount: 1`). The ground, stump and grass never appear and the clock stays at 12:34. Needs real
  script-controlled animation layers. Also the 0.5 dB that slipped: its shafts and pose moved.
- 3438699689 (带你去宇宙): a HUD WE keeps hidden draws in ours. Its pieces are children of a composition
  layer whose `opacity` pass is driven by `shared.g`; whether WE renders a composition layer's children into
  it (so the opacity hides them) is unconfirmed.
- 3749558337: the rain systems (sprite, `spritetrail` and `ropetrail` alike) draw nothing; splashes and fog do.
- 3778592720 (ATRI): 39 dB against the capture; only the sea's bottom edge moves in WE and not in ours.
- 3340796436: the girl now assembles but sits right of and larger than WE's.
- 3498185307: our bokeh is stronger than WE's (the moon blurs), and the date text is smaller.
- 3516294127: shafts a little stronger and more iridescent than WE's (−0.5 dB against no shafts at all).
- Attachments are placed at the bone's rest pose; they do not yet follow the bone through its clip.

### 4.38 Scripted animation, compositions, puppets and rain (2026-12-21)

The round §15 planned, worked on the Windows box against its eight native captures (`papers/_we_captures/windows_1080p`)
and a dump of all 110 library scenes, each build against the one before. Script failures went from 42 of 1877 to 14,
dropped effect chains from about 55 to 3 (two `audio_responsive_oscilloscope`, over the varying limit, and one
`effects/motionblur`, which needs render-target commands).

| finding | evidence |
|---|---|
| **A composition layer owns its children.** They are drawn into it, over a copy of the frame, or over nothing with `copybackground: false`, and its effects reach them | 3497488774's layer 3324 samples composition 1828, which has only children; 3438699689's HUD is hidden by fading the composition holding it |
| **A puppet's effects run on its flat texture, and the mesh draws the result.** Ours ran them on the warped raster, whose 30 % margin a side laid every mask 1.6× too large | 3448877775's character 25.2 → 31.3 dB; warping first with no margin gives 25.5. 2939378650's ghost outlines went |
| **A skinned mesh's colour is premultiplied**, having been blended onto transparent black. Composited as straight alpha it was darkened twice | dark outlines round every puppet; the same character 31.3 → 32.3 dB |
| **`REFRACT` particles show the frame behind them** through their colour, bent by the normal map in slot 1 (x in alpha, y in green, mask in red) by `refract_amount`. A plain multiply left white sprites invisible | §15.4's four rain systems are exactly the scene's `REFRACT` ones; 3689822347 26.37 → 26.97 |
| **`SIZE_DIVISOR` is 2, not 3.22** (§4.20): a quad is half its `size` across | below |
| ~~An object's `rate` override stops at its root system~~: it slows the children too, which leaves as many alive (§4.41) | 3749558337's drops: 3.2 % of the picture changed against WE's 3.1 %, 1.7 % when inherited as an emission rate |
| `g_Alpha`, `g_Color4`, `g_Frametime` are engine uniforms with no annotation | `texture_override` multiplies by `g_Alpha`: 3497488774 lost its fence, ground and dress |
| `overbright` scales a particle's colour | `genericparticle.frag`; the rope rain sets 0.25 |
| **`alignment` places image layers too**: the named edge or corner sits at `origin`, and scale and roll are about it. §4.24 and §4.26 took it for a no-op, which was true only of those scenes | about 60 layers in 17 scenes; 3483152492's whole picture is one `topleft` layer |
| Text hangs from its origin by its alignment, unpadded, and wraps at `maxwidth` when `limitwidth` is set | 3749558337's day starts at x 1120.7 (its origin says 1120) and its clock ends at 1395.7 (1395) |
| MDLA track word 1 means the clip does not key that bone; a block after the tracks can hold per-bone opacity | 13098 of 13100 such tracks never move |
| A `TEXS` frame's first word is its image index | 3448877775: 151 cells over 7 images |
| Published `scriptProperties` must exist while the module loads, colours as `Vec3` | scripts read them at top level |
| NVIDIA's compiler refuses implicit int → float in builtins | most of the dropped chains |

**The size divisor.** 3689822347's bokeh is authored 512–1025 over a disc filling 62 % of its sprite. At 1080p that is
80–160 px for a divisor of 2 and at most 99 px for 3.22; WE's discs run from about 90 to 140, the clearest being about
128. 3749558337's rain agrees (at 2.5 it changes 2.1 % of the picture), linux-wallpaperengine divides by 2 (§4.24), and
3307673833's magic circle, hidden behind the head at 3.22, rings it at 2 as in its preview. The 3.22 rested on no
showcase overflowing its own frame, which a fog bank may. PSNR cannot see any of this: drops land at random in both
renderers, so a scene with the right rain can score lower than one with none (3749558337 25.62 → 25.34).

**Still open**

- 3749558337's rope rain draws as faint dots where WE has long diagonal streaks: `Shape::Trail` pins the sprite to the
  head, where WE stretches it along the trail. It also lacks the mirrored line of text WE shows.
- 3483456356's halo is tilted in WE (`angles.x`/`y`), flat in ours (done, §4.46); its petals are sparser than WE's.
- 3492627662 has a grey panel over the hair at the right, and 2886448075's emblem is shattered; both predate this round.
- 3497488774 opens on its first-run notice, which only a click dismisses and `localStorage` remembers. The host has
  neither, and `desktop` is click-through, so it needs a decision.
- Additive clips are taken as movement since their own frame 0; 3490034653 and 3450697231 use them and have no capture.
- `export`'s particles are still drawn without refraction, and its puppet path was only compiled and unit-tested here,
  since Windows has no headless context.

### 4.39 Native captures at several timestamps (2026-12-21)

Windows captures of a dozen scenes, scored at t = 2/8/15/24. The 30 s clips were made with the cursor at 524,296 of a
1920-wide output, so parallax scenes need `SIMULATE_CURSOR=x,y` (fractions of the canvas); the 12 s clips had it centred.

**Text.** Advances drop their fraction of a layer unit, at em = pointsize × 300/72. The layer's texture is the measured
text plus `padding` on each side. Centred text puts its baseline half the ascent below the origin (every one of eight
captures gained, 0.2 to 2.6 dB). Glyphs a font lacks come from a system face. The raster is straight alpha: weighting
its colour by coverage darkened 0.8 text twice.

**Parallax.** `parallaxDepth` left out is 1; the editor writes zeros out (3689822347's bars sat 120 px off). Scripts
rewrite it (3497488774), as they do `thisScene.bloom*` and other layers' `.text`.

**Vertex effects.** Shaders that move the quad (`transform`, `skew`, `perspective`, `foliagesway`) want it in the
layer's own units about its centre, y up, with room to draw past the layer. A `"shape": "quad"` is a square as tall as
the canvas, and its points may lie outside it.

**Compositing.** Alpha keeps the larger of the two, which shows inside an isolated group (3497488774's notice).

`g_ParallaxPosition` is `0.5 + cameraparallaxmouseinfluence × (cursor − 0.5)` (3438699689: 32.4 dB, against 26.3 for
the centre and 20.4 for the bare cursor).

**Parents.** A chain combines as matrices, not as a sum of rolls and a product of scales: a child turned inside an
unevenly scaled parent scales along its own axes (3438699689's bracket arms were 13 times too long; 5 more scenes).

**A layer's own shader.** A material naming anything but `genericimage*` or `solid*` is the layer's first pass
(2886448075's `flag`, `tint` in four others). A `.tex` without the `ClampUVs` flag repeats: the flag's folds slid off
their clamped map, and wrapping took it from 16.4 to 34.9 dB. An effect's own targets start empty, and
`g_PointerPositionLast` equals the pointer, or `cursorripple` sees a stroke from the corner every frame. Its `fit` size
and frame-to-frame history are not implemented: ripples need a moving cursor, which we do not have.

**Particle time.** Three misreadings hid most of the library's embers, snow, dust and light shafts:

- `starttime` is how long a system has *already* run, not a delay (519 systems set it, 90 of them to 15 s).
- `alphafade`'s times are fractions of a life: in until the first, out *from* the second. None of 457 exceeds 1.
- **A preset with `flags` bit 2 (4) is drawn in perspective**, 88 of the library's 502: the camera stands over the middle
  of the canvas at `height / 2 / tan(perspectiveoverridefov / 2)`, and size, sway and streak all grow by `d / (d - z)`.
  Flakes tracked in 3448877775 sway 24 to 138 units for a `scale` of 20 to 35, and our sizes now fall off as its do.
  `angles` turns a system about all three axes (Rz·Ry·Rx), sprites still facing the viewer. WE fades what is near the
  camera (`g_ParticleNearFadePlane`); the range is the program's and ours, 100 units, is a guess. Nothing captured shows
  a system tilted about x: 3308867900's rain, which recedes into the lake, is the one to look at.
- **An oscillator's `frequency` is in radians a second.** Those flakes take 7 s to sway for a file's 0.8 to 1; embers and
  fireflies given up to 20 flicker below 3.5 Hz. A swaying particle has one frequency and reach but a phase per axis.
- **`colorrandom` picks a point between its two colours**, not each channel by itself: snow is white to grey, never green.
- **`sphererandom` spreads over its area**, not evenly by distance: the density over 3448877775's sky, middle to sides, is
  1.6 in WE, 1.8 that way and 2.5 the other. `sign` keeps it to one side of an axis.
- **A `rope` renderer is one ribbon through the system's particles**, from each to the next (19 presets, mostly mouse
  trails held to control point 0, which `flags` 1 ties to the pointer). At rest it has no length: drawn as sprites,
  3326873240's trail was a blue and white mark mid-picture.
- **A particle system moves with its layer**: a scripted or keyframed `origin`, `scale` or `angles`, its own or a parent's,
  places the emitter every frame (five scenes in the library). 3448877775's `zzz` is scripted to sit at the pointer;
  held at the file's origin it lay over the girl's head. Particles already in flight move along with it, which is wrong
  for a world-space system (`flags` 1) but those are not told apart yet.
- **Scripts get the real pointer in `simulate`**: `input.cursorWorldPosition`, and `cursorMove(event)` when it moves.
  `play()`/`stop()` on a particle layer show and hide the system. Parallax, `g_PointerPosition` and mouse trails still
  take the resting pointer, or `SIMULATE_CURSOR`.
- **`g_Screen` is the canvas's (width, height, aspect) and `g_TexelSize` one texel of it**, not of `g_Texture0` as we had
  it. Without the first 3849031099's `light_pillar`, a blue and gold light over the whole picture, came out as nothing;
  with the second wrong its lamp's bloom spread until it vanished. The picture is now within 0.8 of 255 levels of the
  author's preview on average, by 60-pixel tiles.
- `turbulentvelocityrandom` launches in a cone about up (`scale` 1 = ±90°), turned by `offset` radians, at
  `speedmin`–`speedmax`; `turbulence` pushes along a flow field scrolled by `timescale`. Launch speeds of 100–250 when
  unnamed fit 3778592720's embers in height and count, which closes §15.3. The rest of the unnamed values (fades 0.5,
  flow 500–1000 at scale 0.01, timescale 20) are assumed; the flow's were since measured (§4.44).

An emitter naming no `rate` runs at 10 or more a second (3438699689's dust). A full system fills at once and each slot
waits for its own particle to die. `lifetime` overrides scale lives. `audioprocessingmode` ≠ 0 means nothing happens in
silence (3450697231's red stars). A child system has its own `origin`, `scale`, `angles` and `probability`, and
`eventspawn`/`eventdeath` start it where a particle is born or dies; drawn at full size on top of its twin,
3307673833's 0.55 swirl doubled the circle's haze. PSNR cannot judge particles, which are random: compare the light
they add (our frame without them subtracted from both).

**Particles.** A quad is `size` wide and `size` × texture ratio high. `spritetrail` is one quad stretched along the
velocity by speed × `length`, clamped (the 0.05/10/0 defaults are assumed); `ropetrail` is a ribbon through the path.
`colorn` tints both the birth colour and a colour ramp.

**Puppets.** The mesh is drawn without a clip too, additive clips are measured from the bind pose, and `MDLE` is
editor-only. **Other.** `null` members of package JSON mean absent; `smoothstep(A, A - w, x)` with w = 0 needs a floor.

Open: 3497488774's remaining text error;
3490034653's last rows; 3450697231's card count and sword glow; 3438699689's smoke is thinner than WE's;
3293156956's blue blobs are far brighter than its preview's (no capture). An `eventfollow` child moves with its parent
where a world-space one (`flags` bit 0) should leave its trail behind, and it vanishes with its parent. Roboto Mono and 3483456356's date do not fit the centring rule (weak matches).

### 4.40 Star trails, sharpness, and a scene in 3D (2026-12-22)

**Star trails.** `vortex` pushes along the tangent in proportion to the radius: it is not divided by it, so every star
turns through a like angle and the trails are arcs of one circle (3354366708, and 3307673833's outer blue arcs). A
`sphererandom` that names no `directions` fills a flat disc (`1 1 0`), and a `colorrandom` naming only one end wears
`colorn` twice (3307673833's light; 3497488774 and 3460097090 name both and wear it once; why is unknown). WE's trails
start almost empty and fill over about 30 s where ours start full.

**Sharpness.** A chain runs at the layer's *authored* size, up or down, and its output is shrunk once, through mipmaps.
Running it at the size on screen blurred 3354366708.

**A scene in 3D** (3509243656, `orthogonalprojection` absent; `simulate` only, `export` refuses it). It is seen from the
scene's camera *object*, not from `scene.camera`, which is the editor's: down −z, `fov` vertical. Parents combine as
`translate · Rz · Ry · Rx · scale`. Opaque models come first and alone write depth; the rest follow in scene order, as
its sky is listed after its suns' glow. `scene/mesh.rs` reads `.mdl` models and `render/mesh.rs` paints `generic4`
without lamps: ambient light by the normal's height, plus the emissive colour. There are no lamps, normal maps,
antialiasing or `thisScene.createLayer`. Models draw in flat scenes too: 3354366708's halo rings.

**Pointer.** `input.cursorScreenPosition` is in pixels, and layers hear `cursorEnter/Leave/Down/Up/Click`, hidden ones
too: 3509243656's menu opens by a click on its clock. `SIMULATE_CLICK=<secs>` clicks at `SIMULATE_CURSOR`.

**HDR bloom** follows `hdr_downsample.frag`: a soft threshold, and levels that add `bloomhdrscatter` times over. Two
things are assumed, not read: the knee is `threshold × feather`, and the strength is divided by the mean weight of a
level when that is above 1. Undivided, 23 % of 2927802976's frame is white against 0.8 % in its preview; divided, 1.5 %.
Previews are weak references, and 2967697841 stays far darker than its own either way. A WE capture should settle it.

**Rain past the camera.** 3749558337's `Rope Based Rain` flashed white: its depth is scaled by 25, so ribbons pass close
to the camera and cover the screen. (Superseded: there is no fade, §4.42.) WE fades a particle near the camera over a range its shaders do not name; ours was a
guess of 100 units and is now 500, fitted to the captures of 3749558337 and 3448877775.

**World space, launch speed and tilt.** A preset with `flags` bit 0 is simulated in the world: the object's scale and turn
decide where and how fast a particle is born, and not its size or its gravity. 3749558337 squashes its splashes' box to a
twenty-fifth to lay them along a ledge, and its rings and drops keep their shape there. That a birth velocity follows the
object is read off the meteors whose authors aim them by mirroring the layer (3448877775, 3450697231). In a 3D scene the
flag is not followed yet. A `sphererandom` launches at `speedmin`–`speedmax` in any direction its `sign` allows; its
`directions` shape the sphere only. `rotationrandom` and `angularvelocityrandom` turn about x and y as well as z. Each
layer has a seed of its own (its object id), since two layers of one preset were each other's copy. 3307673833's haze
varies by seed between 62.7 and 65.9 in blue, against WE's 62.8: compare several before calling it a regression.

**Measuring on Windows.** msys2's `timeout` run from Git Bash drops exported variables, `WE_ASSETS` and
`SIMULATE_CLOCK` among them. The scene then draws without stock assets and two builds can compare as identical.
Open: 3448877775's `zzz` lands in one of a few places from run to run, in every build, even with `SIMULATE_CLOCK` pinning
the clock and `Math.random`; compare a build with itself before blaming a change.

### 4.41 How fast particles play (2026-12-22)

Four wallpapers compared by hand (2240586573, 2742178624, 2772653062, 3307673833) differed in how fast or how large their
particles were.

| finding | evidence |
|---|---|
| **An object's `rate` is its system's playback speed**, children included, not its emission rate | 3460097090's embers (`rate` .37 and .45): WE has 13.8 a frame at 44 px/s; ours went from 5.0 at 88 to 11.8 at 40. 3749558337's rain (2.4 and 5) went from 4.08 of moving light to 3.01, WE's being 2.66 |
| **`speed` scales spin as well as velocity** | 3307673833's circle (`speed` .18, 3.141 rad/s): its marks over time slope as WE's do |
| **A sprite sheet plays `sequencemultiplier` times in a life**, and each frame fades into the next | `common_particles.h` picks the frame from the lifetime, and `genericparticle.frag` mixes two. Stock lightning has 64 frames for a life of 0.2 s; 2742178624's birds beat their wings 1.2 times a second, not 30 |
| **Sprites are mipmapped**, their clear pixels first given the nearest colour | 3483456356's petals were ragged, then grey-rimmed without the fill |
| **Without `perspectiveoverridefov`, particles are seen at 95°**, not at the scene's `fov` | inferred, no recording: the editor writes none in scene versions 0 and 1 and 95 in version 3. 1775577022's largest flakes are 5.0 px in its preview, 5.3 at 95° and 3.9 at 50° |

2742178624, 2772653062 and 2240586573 have no recording of WE; the rules above come from scenes that do, bar the last.

A second round (3669681034, 3450697231, 2994243715, 2911866381):

| finding | evidence |
|---|---|
| **A mirrored layer is turned after its effects**, not before | 3450697231's two rings of cards: `spin`'s centre is the picture's own, and so mapped both lie on one point behind the angel, where WE's cards circle; ours circled out to the sides |
| **A box emitter naming no `distancemax` reaches 256 a side** | inferred: no preset writes 256 out, and 3497595750's shooting stars then cross its sky as in its preview. At the 1 we had, 2911866381's all fell down one line |
| ~~An emitter's `sign` means a side only at 1 or -1~~: any size does (§4.42) | 2994243715's rain writes `10 10 10`. Lit by more than 4, 10 and 15 levels, its preview has 3.1, 1.1 and 0.6 % of the picture, ours 3.1, 1.2 and 0.6 %, and kept to one side 7.7, 3.3 and 1.8 %. 3749558337's recording agrees by region |
| A preset's `flags & 2` cuts between a sheet's frames instead of fading | not checked against a recording |
| Refraction maps are mipmapped like the sprites they go with | WE's textures carry them; a slight change |

3669681034's shafts were found as bright as WE's: `lightshafts`' arithmetic fits its preview best at a strength of exactly 1.
They drift over many minutes, so two runs begun at different times differ. `oscillateposition`'s `mask` stays a plain
multiplier: read as at most 1, too little of 3749558337's rain reaches the upper sky.

### 4.42 Measuring WE with scenes of our own (2026-12-22)

Comparing whole wallpapers says that something differs, not what. So these rules come from tiny scenes with known values
(plain squares, one setting each), played in native WE, recorded losslessly and read back as numbers. They need a package
and a `project.json` and nothing else; `we_capture_win.py <dir> --crf 0` records one in about fifteen seconds. A very dark one
is reported as having no first frame, though its `.raw.mkv` is good.

**Particles.** What a preset leaves out:

| setting | WE's default |
|---|---|
| `sizerandom`, `alpharandom`, `colorrandom` | 5 to 50, .05 to 1, 0 to 255, each bound on its own; with no `sizerandom` a speck |
| `velocityrandom` | -32 to 32 across and up |
| `hsvcolorrandom` | 6 hue steps round the circle, saturation and value .5 to 1 |
| emitter | `distancemax` 256; a sphere fills evenly, its hole round, a box's hole square |
| `controlpointattract` | `threshold` 512, its force `scale (1 - distance / threshold)` |
| `ropetrail` | 4 segments, 1 point between two (we had 16) |

- A `sign` of any size names a side.
- `oscillateposition` sways from the birth point, `A (sin(wt + p) - sin p)`. `turbulentvelocityrandom` launches at
  `offset + scale * pi * noise((t + phase) * timescale)`, simplex noise in one dimension.
- **`colorn` moves colours, it does not multiply them.** The preset's own colour is the mean of its last random colour at birth,
  else its first `colorchange`'s start. The difference from that to `colorn` in hue, saturation and value is added to every colour
  the preset names, ends held at 0 and 1; a grey (saturation up to about .01) takes the tint's hue. With no colour of its own the
  particle is simply `colorn`. Scenes of a version before 5 also multiply by it. 72 recorded squares agree to .004.
  3450697231's flames, yellow to red under a red tint, are red to magenta.
- `size` is worn again by each `sizechange`; `brightness` in an `instanceoverride` does nothing.
- **A trail keeps `segments` points, one every `length / segments` seconds**, so its far end stands still, then jumps.
- **A perspective particle is drawn in full until 5 units from the camera**, then not at all. The fade we had was a guess.
  Ribbons are cut there, and are true perspective quads: taken at their middle, 3749558337 fell from 27 to 17 dB.
- **Sprites shrink through the smaller copies stored in the `.tex`**, trilinear; one stored at a single size is sampled as it is
  and aliases. RG88 is grey and alpha, R8 white by alpha, and any other keeps its own colours, opaque ones too. 2994243715's
  drops were 2 to 3 times too bright.

**Text**, from boxes filled with `opaquebackground`:

- WE shapes with HarfBuzz: `GPOS` kerning (26 of the library's 57 packaged fonts) and accents placed on their letters. We use
  `rustybuzz`, which reads fonts with the parser `ab_glyph` already does.
- A line is measured from the pen at its first glyph with ink to its last glyph's ink. 3497595750's weekday, between
  full-width brackets, is therefore off centre: 26.4 dB became 35.0.
- A space after a glyph from a fallback face is that face's.
- Ascent is rounded up to a unit, line spacing to the nearest. Centred, a line's baseline is half the ascent below the origin;
  at the bottom, the text ends one unit above it.
- Text with effects is drawn at the layer's own size, run through them, and then shrunk.

Library scenes that these changed were compared with their recordings. Those of 2026-12-21 had the pointer at about
(.27, .28) of the window; without `SIMULATE_CURSOR` a scene with parallax scores up to 11 dB too low.

Not measured: two `colorn`-tinted colour lists, bare `oscillateposition`. Not done: a text's filled
background, which one visible layer of the library has (3438699689); scripts that set a text's `font`.

### 4.43 Every installed scene against its recording (2026-12-22)

There are now 111 recordings of native WE (`papers/_we_captures/windows_1080p`), and 109 were put beside ours: WE, ours,
the difference, and the difference of their movement (3497488774's could not be read, 3689822347 has no package here). The
mean went from 33.8 to 34.6 dB, 20 scenes up by more than .3 and 6 down; the three largest drops are random particles falling elsewhere. What that turned up, with the PSNR before and after:

| rule | evidence |
|---|---|
| A preset without a `renderer` draws plain sprites; an *empty* list draws nothing, though its children run | light shafts of 3028090166, 1842862286; 2582765611, 3219908811 |
| `g_PointerPosition` is y **down** (`xray`, `cursorripple` turn it over); `g_ParallaxPosition` stays y up | 3640882040 17.1 to 25.7, 2939378650 22.4 to 29.0 |
| `g_EffectTextureProjectionMatrixInverse` takes the canvas to the layer: the pointer is found on the layer's own rectangle, scaled, rolled or mirrored | 3640882040 25.7 to 28.3 |
| A checkbox bound to a vector changes nothing | 3416928710's ring kept its place: 30.6 to 33.3 |
| A script's `getVideoTexture()` sets the video's `rate`, pauses it and moves it | 3448877775's curtain at twice the speed: 30.7 to 33.2 |
| An effect's `copy` command keeps a buffer for the next frame | `motionblur`, five visible layers; without it the whole effect was dropped |
| An image whose material sets `LIGHTING` is lit by the scene's lights | 3047405322 17.8 to 35.0 |
| Text keeps a `brightness` over 1 in an HDR scene | 3291326967 29.0 to 34.4 |
| A particle's colour is capped at 1 *before* its alpha, unless the scene is HDR | 2988220000's fog, 29.9 to 34.5 |
| Scenes without a `version` write `color` out of 255 where later ones write `colorn` | 1416262313 30 to 39, 1467733347 21 to 36 |
| `RegExp.$1` to `$9` exist | 2932157836's clocks threw without them |

3082696405 went from 27.7 to 31.2 over the whole pass.

**Child systems and starts**, from scenes of our own as in §4.42:

- A system's first particle comes one interval (1 / rate) after it starts; a burst comes at once.
- A child's `maxcount` is how many copies of it run at once. An event with no copy free is lost, and a copy is busy until its last
  particle is gone. `eventfollow` stops emitting when its parent's particle dies; a spawn or death child with a rate never stops.
- Every system has a head start of its own `starttime`, not its parent's. What its parent bore during the parent's sets off nothing.
- All of a preset's emitters count, each at its own `controlpoint`. A control point's `flags & 1` ties it to the pointer and
  `& 2` puts it in the world.
- `vortex` turns clockwise for a positive speed.
- `mapsequencearoundcontrolpoint` places particle *i* clockwise from the top, 32 to a round unless told; `mapsequencebetweencontrolpoints`
  places it at *i* / (count - 1) from point 0 to point 1. `remapvalue` scales its input by 2 unless told. The numbers are in the
  tests of `particle.rs`.
- A sprite with `flags & 1` stands upright.

**Light.** `scene/light.rs` collects the lights, and the layer's chain starts with a pass of ours (`shader/glsl/lit.*.glsl`), a
Cook-Torrance surface seen from straight ahead with the material's normal map. A lamp's strength is colour x intensity x
radius squared / distance squared: in this generation of WE's shaders nothing ends at the radius. A spot shines along its own x axis, and
`innercone` and `outercone` are half angles. Its `intensity` may be scripted. Only `genericimage2` and `3` are done, as nothing
installed lights a `genericimage4`. The reflection such a material may ask for is not drawn; the haze of `castvolumetrics` came with §4.49
(3287715210, 3465215190).

**Still open.** `fluidsimulation`'s `swap` came with §4.48.
3358871872's oscilloscope passes more between its stages than GL allows; it draws nothing in silence. Media sessions do not
reach the scripts. In a comparison, a scene that fades in has no sudden first frame to date WE's clock by (3047405322 was 2.4 s
out), and `xray` needs the recording's own pointer: 3055600522 looks wrong only because its position was not saved.

### 4.44 WE's turbulence, how many particles there are, and text under effects (2026-12-23)

3035951916's orbs crowded together at the bottom left, twelve of them where WE has three. Both halves were ours. Again from
scenes of our own (§4.42), some 1500 particles followed frame by frame.

**`turbulence`** adds to a particle's velocity, each second, `speed * mask * (n(x, y, z), n(z, x, y), n(y, z, x))`, where `n` is
simplex noise at the particle's place times `scale`. The place is in the system's own units, and in the scene's for a world-space
system, so that all of them share one field. `timescale` moves the place by so many units a second of the system's clock, along all
three axes, and the clock starts with the scene, not with the head start. Each particle is a further 0 to
`phasemax - phasemin` along; a phase that is the same at both ends does nothing. Left out, `scale` is .01, the speeds 500 to 1000 and
`timescale` 20, as we had guessed. We had pushed always at full speed, at twice the scale, in a field of each system's own.

The noise is the usual one, Perlin's table and the twelve edges of a cube, but for a slip: the far corner of a cell is looked up
as (1, 1, 0) and not (1, 1, 1). Without the slip a third of the particles go another way; with it, half of them end within .5 px of
WE's after 26 px, which is what a recording resolves. The z part is taken from the pattern of the other two, not seen.

**How many.** An object's `count` multiplies how often particles come, its child systems' too, and neither `maxcount` nor a burst. A full
system fills a place one interval (1 / rate) after it is free, not at once. `mapsequencebetweencontrolpoints` places from its first point, wherever
the emitter's control point is; we counted that offset twice.

**Text with effects** was found by giving words effects of our own that show what they read. They start from the frame beneath the
layer's rectangle, turned and scaled as it is, with the glyphs blended onto it: the colour is the frame's between the letters, and the
alpha is the glyphs' coverage times the layer's alpha, *squared*, since one blend serves both. What comes out goes onto the frame as straight
alpha, without the layer's alpha again, so text at 0.5 with any effect shows at 0.25. `copybackground` changes nothing. So
3354366708's date has a bright reflection (`reflection` adds to a colour that is the sea's already), and `vhs` leaves 2582765611's clock pale
fringes, not saturated ones. We began from the glyphs on black. (`LiveLayer::ink`; `export` still does.)

**`outline`, `spacing` and `opaquebackground`** were not read at all. An edge is `outlinethickness` layer units wide outside the letter, with sharp
corners, and mixes with it before either is blended; `spacing` is added to every gap between letters (x) and lines (y); the background fills the
padded box at the layer's alpha, and `backgroundbrightness` does nothing. 3804689861's clock has the first two, and three scenes the last. Not seen:
where `spacing` puts lines aligned to the top or bottom.

**`systemfont_` names** are eight, and WE opens a Windows file for each: arial, calibri, cambria, comic, consola, micross (`sansserif`), segoeui and verdana.
We looked for families by the short names, and `calibri`, `comicsans`, `segoe` and `sansserif` can miss that way: 3354366708 was in Arial. Elsewhere a free
face of the same widths is tried first.

### 4.45 Layers between pixels, and text by way of a buffer (2026-12-29)

**WE puts a layer at a fraction of a pixel**; we rounded every rectangle to whole ones, still, moved by a script or shaken by the
camera. 3749558337's background is 2162 units tall on a canvas of 2160, so at half size it lies half a pixel up, and the whole
picture was off by that. `StaticImage::place` and `simulate`'s rectangles are now exact. A still layer without effects is resampled once,
from its texture, onto the pixels it covers (`compose::placed_tinted`), so that it is not blurred a second time. Against the recordings, in dB:
3749558337 27.4 → 32.0, 3479521040 27.8 → 35.2, 3219908811 27.6 → 30.9, 3438699689 37.3 → 39.8, and a dozen others by up to two. A
composition layer stays on whole pixels: it shows the frame beneath, and each one between pixels would soften it.

**A canvas of the screen's shape but for the rounding covers it**, where another shape is letterboxed: 3494616159's 8192x4606 is 1079.5
rows at 1920 across, and is drawn at 1080/4606, 0.417 px off to the left. Every other rectangle tried was 2.5 dB worse. Its effect buffers are sized
from the exact extent too, since the rounded one came to 8193 texels, one past what we allow (28.6 → 34.3 with both).

**A blend mode reads one copy of the frame**, pixel for pixel and in the frame's own format; we resampled one for each layer, in eight bits,
which cut HDR off at 1.

**Text by way of a buffer.** 3490034653's `D a y` is at alpha 0.4 and cannot be seen in WE. The layer has `ledsource` (light the
machine's LEDs with it), and in a scene of our own a text at 0.4 shows at 0.064 with that and at 0.402 without. A text with `ledsource` or a
`colorBlendMode` goes by the buffer that effects start from (§4.44), so its alpha is squared, and put down as straight alpha it is
multiplied by its colour's share again: 0.4 → 0.064, 0.7 → 0.338, 0.9 → 0.725. Images do none of this. A glyph's alpha is
also cut to a step of 1/255, not rounded. Twelve cases match in every flat colour (`model::text_buffered`). Six scenes have such text: 2862539849
gains 1.0 dB and 3490034653 0.6, the other four move by .35 at most, two of them down.

Looked at and not a fault of the drawing: 3749558337's progress bar is hidden by its script unless a media player plays, as one did during the
recording; 3490034653's hair is 13 levels too bright with our sunbeams and 14 too dark without, which are random.

### 4.46 The song that is playing, and layers turned out of the plane (2026-12-29)

**WE looks at the machine's media player once a second and tells the scripts what changed.** Read off it with a player of our own (made-up
titles, covers of known colours). In order: `mediaStatusChanged {enabled}` at the first frame; about half a second in
`mediaPlaybackChanged {state}` (0 stopped, 1 playing, 2 paused), `mediaPropertiesChanged`, `mediaThumbnailChanged`, and `mediaTimelineChanged
{position, duration}` in whole seconds, which is what the player last reported and not carried on in between. 22 of 124 scenes have such scripts.

- A cover's colours: its pixels are counted by whole degrees of hue, each weighing saturation times value. `primaryColor` is the
  heaviest degree, `secondaryColor` the heaviest after multiplying by the distance in hue to the first, `tertiaryColor` by the
  distances to both; hues within 10° are passed over. `highContrastColor` is white if black stands out less than 2.5 from the
  primary, else black; `textColor` is the second or third, whichever stands out more, if by 3 or more, else the contrast colour. No cover:
  all black.
- `$mediaThumbnail` and `$mediaPreviousThumbnail` (`usertextures`, by slot) are this cover and the last. **The middle of the cover is cut to the
  shape of the texture it takes the place of**, or of the layer before it is scaled where a layer is the cover, never stretched, and
  `g_TextureNResolution` is what is left of it in its own pixels: a 400x200 cover over a 200x400 texture is 100x200. Four recordings of such
  layers match to 47–52 dB.
- `effects.N.visible` can be a script (ten scenes): an effect it hides hands on what it was given (`EffectChain::hide`).
- A script's `color` reaches an image as well as a text (13 scenes); it was baked into the pixels.

`simulate` listens on Windows (`media::sessions`); Linux and macOS have no listener yet. A dump hears nothing unless `SIMULATE_MEDIA`
names a JSON file with a song (`title`, `artist`, `cover`, `position`, ...), and `SIMULATE_MEDIA=off` turns it off in a window.

**A layer turned about x or y is drawn as it looks from straight ahead**: `Rz · Ry · Rx`, its parents' before its own, with no
perspective of its own. Ten squares in tilted, nested and unevenly scaled groups match WE's to three decimals. What comes of it is a
parallelogram, so an `Anchor` has a `slant` beside its roll and scale; it was dropped for a layer turned inside an unevenly scaled group too. A script that
gives one number for a scale sets every axis to it, sign and all: 3483456356's halo, published at `5 -3`, turns over at 4.5. `export` has
no slant.

A wallpaper that fades in from black (3047405322) starts our comparison late: compare it after the fade.

### 4.47 The pointer (2026-12-29)

`simulate` now follows the pointer over its window with all that WE does, not its scripts alone (`simulate::Pointer`):

- **Particles.** A control point with `flags` bit 0 is the pointer (`Placement::pointer`): 38 of 124 scenes have one. An emitter that stands on it is a
  mouse trail, whose particles stay where they were born; `controlpointattract` with a negative `scale` keeps motes and fireflies away
  from it. Before the pointer has come to the window there is none, and a trail emits nothing. 3219908811's and 3233141951's petals lie
  where WE's do in recordings that say where the pointer rested (31.0 → 31.5 dB, 31.8 → 32.1).
- **Shaders**: `g_PointerPosition`, `g_PointerPositionLast` and `g_ParallaxPosition`; a chain that reads one is drawn again when it changes.
- **Camera parallax** (§4.33), re-resolved each frame. A layer moved there live scores as one prepared there.

How the parallax eases after the pointer came with §4.50. Where the pointer is under a `zoom` other than 1 is reasoned, not seen.

### 4.48 Sound, videos and layers that scripts make (2026-12-29)

**What a wallpaper hears.** About 73 of the library's 110 scenes react to sound. WE's figures were read off a scene of ours that draws every band
as a grey cell, while tones, noise and beats of known level played (`audio.rs`; a model of it stays within 0.012 to 0.038 of three recordings):

- WE listens to the default output, after its volume slider, at its own input volume of 50.
- The last 29 ms (1280 samples at 44.1 kHz), padded to 1920, go through a plain Fourier transform with no window. Lines are 23 Hz apart and used up to
  the 640th (14.7 kHz).
- 64 bands a side, each as loud as its loudest line. The k-th ends at line `max(k + 1, ceil(640 * ((k + 1) / 64)^4))`. 32 and 16 bands
  are the loudest of each two and four.
- Lines weigh more the higher they are: 1 in the bass, 2.4 at the 41st, 5.6 at the 105th, 14.6 at the 290th (`WEIGHTS`).
- A band is shown over a third of the loudest line lately, at most 1. That measure rises at once, falls by 0.5 a second and stays from
  0.001 to 1. Bands ease with a time constant of 50 ms; true silence empties them at once.
- `pulse`, `shake` and particles' `audioprocessing*` take the mean of a range of the 16 bands through `smoothstep(bounds)` and a power.
  The defaults of the particles' (0 to 1, power 1, all bands) are inferred.

With a steady chord playing, nine scenes' bars stand as WE's do (3302432630 20.0 dB without them, 23.1 with; 2258972713 26.2 and 30.2).

**What a wallpaper plays.** 68 sound layers in 61 scenes (`sound.rs`). A layer is as loud as the *square* of its `volume` times WE's own setting, and a file with one
channel twice as loud as one with two; all six tones of a test scene came out as WE's to four places. A video wallpaper's sound goes by the setting
itself, not squared, and starts over with its picture. WE starts at half volume, and so do `--volume` and the library.

**Video wallpapers** (33 here) play live as a scene of one layer (`scene::film`), read from disk as they go: the largest is 2.5 GB. A stream that names no colour
matrix is BT.709 past 576 rows and BT.601 up to there, recorded at five sizes. It is so for videos in scenes too: 3483152492's colours were off
by 1.45 levels and are by 0.12 now, 3804689861's by 1.21 and by 0.20. Frames match WE's at 41 to 49 dB.

**`createLayer`.** Seven scenes add layers from a script, six of them the bars of a spectrum. Since a layer's textures are made once, the scripts
are run beforehand to see what they ask for (`scene::made`, `scripting::rehearse`); those layers are in the scene from the start, hidden, and
handed out as they are made again. `models/bar.json` in a script from workshop item N is `models/workshop/N/bar.json`. A layer hands out
copies of its vectors and keeps copies of what it is given (recorded): 2258972713 moves one vector along to place 64 bars.

**Which size a pass draws at.** Recorded with a shader that shows its own size: every pass but the last draws at the layer's *authored* size,
and the last at the size on screen, being drawn onto the screen itself. Composition layers had done all of it at the size on screen
(2487042463 37.6 to 42.0 dB, 3479521040 34.3 to 37.9, 2742178624 33.9 to 35.4). On pictures the last pass's size makes no difference worth having.

**Effects that remember.** `cursorripple` and `fluidsimulation` read buffers that they draw only later in the frame. What they find there is last
frame's (`render::carried_over`), after the `swap` commands that make two buffers trade places. A buffer with `fit` is the layer shrunk until its longer side is no
more than that, rounded down, never enlarged (nine sizes recorded: 600x200 at 256 is 256x85, 200x100 stays). `rgba8888` holds 8 bits in an
HDR scene too, since ripples count on being cut off at 0, and the `…f` formats hold floats in any scene. `g_Frametime` is the real one now,
and `g_PointerState.z` is whether the button is down. A dump draws five seconds of frames first. 2967697841's smoke takes the shapes WE's takes
for its first second and then goes its own way: it depends on the frame rate, and shows at an opacity of 0.11. A fluid lit by the scene's lights is seen by ambient light only.

**Scripts** can now ask `getTransformMatrix`, set `horizontalalign` and `verticalalign` on a text, and make a layer let clicks through (`solid`). The
scripts that still fail here (3047405322, 3219908811, 3326873240, 3470764447, 3819548334) are broken in themselves: WE's log has
the same errors.

Not matched, and in no scene here: an image whose material is a `genericimage2` without `version` ignores the layer's colour and alpha, and `brightness` does
nothing outside HDR.

Not measured: the particles' defaults above, what a hidden sound layer does, and sound with more than one speaker pair. Hearing and playing are Windows' alone so far.

### 4.49 The air around a lamp, and particles on request (2026-12-30)

**`castvolumetrics`.** A point lamp lights a ball of air as wide as its `radius` (`light::haze`, `haze.frag.glsl`). Two scenes here have one. Read
off three scenes of 18 lamps, each with one setting changed; ours are within one level of WE's in all, HDR or not:

- With `u` the distance from the lamp over its radius and `h = sqrt(1 - u²)`, the light is `intensity * colour * 0.125 * (1 - exp(-density * h))`
  times the mean of `(1 - r)^volumetricsexponent` along the line of sight. A light of `E` covers what is beneath by `1 - exp(-E)`.
- The mean is over 8 places, 48 for a lamp with `castshadow`. That is visible: the few come out a tenth brighter.
- It lies in the lamp's place among the layers, over those before it and under those after. The lamp's `z` and its `exponent` change nothing.
- `intensity` can be keyframed (3465215190's lightning) or scripted.

3287715210 goes from 36.8 to 37.2 dB and its colours from 0.34 levels off to 0.15; 3465215190 from 35.1 to 36.0, and 0.68 to 0.18.
No scene here has a spot lamp's haze, and it is not drawn. Neither is a shadow in the air: images cast none.

**`emitParticles(n)`** (3497488774's petals at a click) has every emitter of the system bring out `n` more at once, or one for anything but a whole number,
as far as `maxcount` has room. The object's `count` and `rate` do not matter. Twelve cases recorded, and all twelve counts are WE's.

**A text's effect buffers follow its words** (`EffectChain::resize`). They were as large as what the script said first, and 2932157836's clock says
nothing for a second: its glow stayed a few pixels wide. The same scene's `instance.textures` is the picture a solid layer shows until there is a
cover, a music note, where ours was white. With both, 29.9 to 44.2 dB.

### 4.50 The parallax after the pointer, keyframe curves, and HDR text (2026-12-30)

`we_capture_win.py --moves` steps the pointer while WE is recorded. A scene of two squares, one that a script keeps under the pointer and one of
parallax depth 1, gives both from the same frames: each frame of `dt` seconds closes `10 * (1 - cameraparallaxdelay / 3) * dt` of the way that is
left. At delays of 0.1, 1 and 2 what is left falls by 10.3, 6.9 and 3.4 a second, where the rule in frames gives 10.1 to 10.6, 6.9 to 7.1 and 3.4. At 0 the
picture is there in the next frame, and at 3 it never moves. Ours took as many times the delay, a second for 63 % at a delay of 1, where WE needs a seventh.

**Keyframe curves** (`model::ease`), the ones the notes above gave up on. Ten squares crossed the screen on ten curves, one of them straight for a clock. A tangent's
`x` is a share of *half* the way to the next key, and its `y` is in the value's own units; one that is off lies on its key. All ten fit to 0.4 px in 1500, but the one
whose handles overlap (`x` 2), to 1.9. Read as a share of the whole way, a fade with the editor's usual 1 and -1 held still and then jumped.

**HDR needs bloom.** With `hdr` on and `bloom` off WE draws as without either, to the last level in twelve texts: a `brightness` over 1 ends at white. Of the nine
scenes here that ask for HDR only 3264236084 has no bloom. With both on, a buffered text (§4.45) has its brightness on the glyphs alone; ours also lifted the frame
beneath that the buffer holds. Twenty-four patches are within three levels of WE's. 2862539849's credits now fade as WE's do from 0.5 opacity down.

### 4.51 A single number for a particle's angle (2026-12-30)

`light_shafts_1` gives its `rotationrandom` as `-0.4` to `-0.3`, the only angular bound in the library that is not a vector. We put the number on all three axes, so
3302432630's beams were tilted away from the viewer and leaned 12 to 16 degrees. Recorded alone at eight moments, WE's lean 20 to 22: the number is a turn about z
(`particle::about_z`). Ours now lean 20 to 24. The same reading for `angularvelocityrandom` is taken by analogy; nothing in the library shows it. WE's beams are also up to
a fifth brighter in that clip, which their random colours (110 to 170) can account for, so nothing was changed there.

### 4.52 Videos decoded ahead, and their sound beside them (2026-12-30)

All 33 of the library's video wallpapers opened and played, but the window stood still for 11 to 69 ms whenever one of the 14 shortest came round: `rewind` and the first
frames after it ran in the frame that needed them. The fps line's new `longest`, the longest wait between two frames, shows it; the average did not.

- `video::Playback` decodes on a thread of its own, 0.15 s ahead (3 to 12 frames, up to 150 MB in 4K), and goes on across the loop. The wait there is now 4 to 11 ms,
  with three videos playing at once, and the decoder never fell behind after the first half second. A dump waits for its very frame: 42 of 42 are the same as before,
  round the loop and in three scenes with videos too. A layer nobody has asked for decodes nothing.
- A damaged packet is passed over, where it used to close the wallpaper.
- **Sound follows the picture** (`Wish::at`). The picture's clock began before the window was open and the sound's when it first played, so the sound was behind from the
  start, and nothing brought the two together again. The clock now begins with the first frame, and a film's sound more than 60 ms from its picture goes to where that is,
  at most every 2 s. Seeking in real films lands on the same sample as playing up to it, at worst 22 ms off. Not listened to: the runs were silent.
- The clock a video goes by is an `f64` (`State::clock`): an `f32` of seconds moves in steps of 8 ms after 36 hours.

### 4.53 Web wallpapers (2026-12-30)

All eight of the library's play (`web/`): a window with the browser Windows has, `WebView2`, and a script of ours that runs in the page before its own (`host.js`). Two pages
that wrote down whatever they were told, played in WE, gave the rules:

- `applyUserProperties` gets all of `general.properties`, as in the file, some 15 ms after `load`, and `applyGeneralProperties` comes next. A `wallpaperPropertyListener` set
  later hears nothing. WE passes its whole configuration to the second; ours passes `fps` alone. Neither holds `requestAnimationFrame` to that.
- The audio listener is called 30 times a second with an array of 128, silent or not: the left side's 64 bands, then the right's (`audio::Levels`).
- Of each kind of media news the listener registered last is the only one. Registering any has everything told again. Colours are `#C82727`, a cover is a PNG as a `data:`
  address, which is empty after its comma for a song without one.
- `wallpaperRequestRandomFileForProperty(name, f)` answers `f(name, "")` at once when no folder is chosen. `window.open` gives `null`. Sound starts without a click.
- WE reads pages from `file:` and refuses files outside the wallpaper's folder. Ours have `http://w<folder>w.wallpaper.localhost/`, which reaches that folder and nothing else
  and counts as secure. So a file the user picks elsewhere cannot be shown yet; there is no way to pick one either, and all in the library are empty.
- WE shows a local page in an `iframe` as blank; ours shows it. None here has one.

Ours refuses new windows, dialogs, downloads, permissions and leaving the wallpaper's address. What goes wrong in a page is printed. A minimized window pauses its page.
`--volume` turns media elements and `AudioContext`s down beneath the page's own volume; that WE does so in proportion is assumed. `--scale` does nothing.

Compared in 1080p, in silence: 3679122549 and 3419679793 are at a median of 59 and 52 dB over the tiles, 884307090 and 2681264792 look the same but move at random, and 1748506393 is
black in both until there is sound. 1403160205, 1828698678 and 3115349801 were looked at, not compared.

`WebView2Loader.dll` is not used (`web/runtime.rs`): the GNU toolchain would link to it, and then not even a scene would start without it beside the executable.

### 4.54 The desktop background on Windows, and pausing (2026-12-30)

`desktop` works on Windows (`desktop/explorer.rs`). Explorer told `0x052C` makes room behind the icons. Here (build 26100) `Progman` has `WS_EX_NOREDIRECTIONBITMAP` and
holds `SHELLDLL_DefView` and a `WorkerW`; ours goes between them as a layered child. Older versions have a `WorkerW` behind the window with the icons, and ours goes into that:
written from what is known of them, not tried.

- **OpenGL's own frames never show there.** `SwapBuffers` succeeds, the picture behind stays. Setting the layer's opacity again, moving the window in once it draws, and a container
  around it change nothing; the browser of a web page shows, since it composes. So a frame is drawn into a texture shared by `WGL_NV_DX_interop2`, copied to a swap chain made for
  composition, and `DirectComposition` puts that into the window (`desktop/canvas.rs`). A driver without the extension is refused.
- `PrintWindow(Progman)` shows the picture behind whether or not we are seen, and Windows.Graphics.Capture will not take `Progman`. A DWM thumbnail of it is what is on the screen.
- The mouse is Explorer's: our window is disabled and transparent to it. The pointer is looked up each frame, and a press counts when it began on the desktop. A page gets both as messages
  to `Chrome_RenderWidgetHostHWND`; Chrome follows each with a `mouseleave`, since the pointer is not over it.
- When Explorer ends, its children go too. The program starts itself over and waits for the next desktop. Tried with a stand-in `Progman`, not with Explorer.
- A new wallpaper asks the old one to close once it has a first frame.

**Pausing** is by the user's own WE settings: for maximized windows and full-screen ones. Four times a second the top-level windows are measured without their invisible borders: one that covers a
screen counts on any screen, one that covers what the taskbar leaves counts on ours. Cloaked windows, the shell's and those transparent to the mouse (overlays) do not. A locked screen
pauses always. The scene's clock stops with it, on macOS too, so a video or a song goes on where it was. 2240586573 takes 27 % of a core playing and .5 % paused. Not done: pausing
on battery, when another program plays sound, or by program; more than the main screen.

### 4.55 A wallpaper's own settings (2026-12-30)

WE's panel beside each wallpaper (`general.properties`). 118 of the 152 wallpapers here have something in it, up to 371 rows.

- **The library app keeps only what differs** from `project.json`, as `{"name": value}` in its own data folder (`settings/<source>-<id>.json`),
  never in the wallpaper's folder, which Steam puts back. The engine reads the file with `--properties`, on the desktop and in a window; a name
  the wallpaper no longer has, or a value of the wrong kind, is passed over (`settings::over`).
- **A page is told at once**: `web/view.rs` looks at the file four times a second and passes on what changed, whole objects as WE does. **A scene
  starts over**, for its settings are baked into textures, chains and scripts. On the desktop the new one takes over as any other does; in a window
  `--in-place` opens it at the old one's place, behind it, and asks the old one to close after the first frame.
- **Conditions are JavaScript** over `name.value`, and come from strangers, so `ui/src/condition.ts` reads them itself and never evaluates them.
  Checked against real JavaScript: all 294 distinct conditions of the library, with the published and 24 random sets of values each, 27 725
  comparisons, no difference. One that fails (`value==ture`, a setting that does not exist) shows its row; what WE does then is not known.
- **Labels are markup** too. They are rebuilt from a short list of tags; pictures from the web are left out, and links open in the browser.
- **Files picked for a page** are hard-linked (copied from another disk) into a folder of the engine's own, one per wallpaper, served under a
  second address (`web/picked.rs`). Pages build `'file:///' + value`, and `host.js` puts the address there: in `src`, `fetch`, styles and markup.
  A page never learns the path. A `fetchall` folder is listed again when the settings change, not when its files do.
- **`scenetexture`** puts a picture in the place of a texture: a material names the setting in `usertextures`, and `scene/picked.rs` lays the
  picture over the archive under a new name. It is cut to the shape of the texture it replaces, as an album cover is (§4.46). That is an
  **assumption**: WE took no picture from a path written into `project.json`, nor from its `-control applyProperties`, so it was not measured.
- What the user has chosen in WE itself is in its `config.json` (`wproperties`), and one button takes it over.

Not done: a page's folder watched for new files.

## 5. The `common.h` problem

### 5.1 What is missing

Shaders `#include` four headers that ship with **Wallpaper Engine itself**, not
with wallpapers:

- `common.h`
- `common_fragment.h`
- `common_blending.h`
- `common_perspective.h`

None are in the package.

### 5.2 Chosen approach: write our own shim

Measured usage across the sample's six shaders is small:

| Identifier | Uses | Meaning |
|---|---|---|
| `texSample2D` | 18 | texture sample wrapper |
| `CAST2` / `CAST4` | 13 | HLSL-style splat constructors |
| `mul` | 5 | HLSL matrix multiply (operand order differs from GLSL) |
| `M_PI`, `M_PI_2` | 6 | constants |
| `saturate` | 3 | `clamp(x, 0, 1)` |
| `frac` | 2 | `fract` |

That is a shim of roughly 30 lines, not a library. WE's shader dialect is
HLSL-flavoured GLSL because the same source is compiled for both D3D and GL —
so most of these are mechanical HLSL→GLSL aliases.

**Watch out for `mul`.** HLSL's `mul(v, M)` is row-vector convention; GLSL's
`M * v` is column-vector. Getting this backwards produces plausible-looking but
wrong geometry. It needs a deliberate test, not a guess.

`common_blending.h` (blend modes, driven by the `BLENDMODE` combo) and
`common_perspective.h` (vertex transforms) are larger surfaces than the core
shim and should be filled in on demand, per effect.

### 5.3 Fallback and verification

- **Fallback:** a `--we-assets <path>` flag that reads the real headers from a
  Wallpaper Engine install. Useful for cross-checking our shim and for effects
  whose helpers we have not yet reimplemented. These files are **never
  redistributed** — read from the user's own install at runtime only.
- **Verification:** golden-image comparison. Render a frame with the shim, then
  the same frame with the real headers, and diff. That converts "does our shim
  match?" from guesswork into a measurement. This is the highest-risk area of
  the project and deserves the strongest verification.

### 5.4 Vertex shaders

Effect vertex shaders compute varyings (`v_TexCoord`, `v_Bounds`,
`v_TexCoordMask`) and include `common_perspective.h`. Two options:

- **(a) Run them as written**, supplying the standard `g_ModelViewProjection`
  style uniforms. Faithful, but pulls in the whole perspective header.
- **(b) Substitute our own fullscreen-quad vertex stage** that produces the
  varyings the fragment shaders actually read.

Start with (b) for the fullscreen post-process case — it is far less surface —
and fall back to (a) if any effect's vertex stage turns out to do real work
(some sway effects may displace per-vertex). Decide per effect, not globally.

---

## 6. Shader translation target

Source dialect: GLSL ~1.20 with `varying`, `gl_FragColor`, plus HLSL intrinsics
and `[COMBO]` preprocessor options (`NOISE`, `DIRECTION`, `MASK`, `BLENDMODE`,
`RAYMODE`, …) that select variants via `#if`.

The preprocessor must therefore: resolve `#include`s against our shim, inject
`#define`s for the combo values chosen in `scene.json`, and rewrite the dialect.

| Option | Pros | Cons |
|---|---|---|
| **wgpu + naga**, translating to GLSL 330 | Cross-platform (Metal/Vulkan/DX12), actively maintained, future-proof on macOS | naga's GLSL *frontend* is less mature than its WGSL path; may hit unsupported constructs |
| **glow + glutin** (OpenGL 3.3/4.1) | Accepts near-source GLSL, least translation work | OpenGL is deprecated on macOS (capped at 4.1); a dead end long-term |

**Decision: glow + glutin, reversing the recommendation below.** Measured
against the real corpus rather than assumed: naga's GLSL frontend rejects
combined `uniform sampler2D` declarations and bare (non-block) global
uniforms, both used throughout, so 0 of 12 sampled shaders parsed. glow+glutin
compiles all 28 corpus shaders through a real GL 3.3 core context with only
the mechanical dialect rewrite `preprocess.rs` already does. OpenGL's macOS
deprecation is a real long-term cost, accepted for now; `naga`'s SPIR-V path
remains the documented escape hatch if a future macOS drops OpenGL outright.

*(Superseded reasoning, kept for the record: "We need a preprocessor
regardless… so `varying`→`in`/`out` and `gl_FragColor`→a declared output is a
small increment on work already required" — true, but it assumed naga's GLSL
frontend would accept the corpus's shaders at all, which it did not.)*

### 6.1 HLSL-isms the GL driver rejects (`shader/hlsl.rs`)

The dialect rewrite is not enough. Wallpaper Engine compiles the same source as
HLSL on Direct3D, and workshop authors write against whichever backend they run,
so shaders that have only ever been compiled on Windows carry constructs GLSL
rejects. A rejected shader drops that layer's **entire** chain, and six chains
across four corpus scenes were being lost this way — including `lens_flare_sun`,
which is the whole reason `scene_example8` rendered with no sun on the horizon.

Eight constructs account for every failure. HLSL's rule behind the first four is
*implicit truncation*: a wider vector assigned to or combined with a narrower one
silently keeps the leading components. GLSL does exactly that through a
constructor — `float(v3)` and `vec2(v4)` are legal — so the fix is to make each
conversion explicit rather than to reimplement it.

| construct | GLSL says | seen in |
|---|---|---|
| `float g = <vec3>;` | incompatible types | `edge_glow`, `lens_flare_sun` |
| `int i = <float>;` | incompatible types | `test_shader` |
| `albedo.rgb = <vec4>;` | incompatible in assignment | `gaussian` |
| `<vec4> * <vec2>` | `*` does not operate on those | `iris_movement`, `gaussian` |
| `texSample2D(t, <vec4>)` | no matching overload | `bokeh_blur` |
| `(a < b) * 6.0` | `*` does not operate on bool | `gaussian` |
| `max(0, <vec3>)` | no matching overload | `test_shader` |
| `vec2 k[N] = { … };` | syntax error at `{` | `bokeh_blur` |

**Decision: lexical relaxation, not a front end.** The passes rewrite only when
they can identify the operand types from declarations in the same file, and
leave the source untouched otherwise — so an expression the module does not
understand compiles exactly as it did before, and a wrong guess is impossible
rather than merely unlikely. That conservatism is what makes a lexical approach
defensible here, and it is also forced: the source still carries `#if`
directives, since §6 leaves conditionals to the driver, so there is no single
well-formed parse tree to work from. `glsl-lang` and `naga` were both considered
and both want a directive-free unit.

Type information comes from one sweep for `<builtin type> <name>` pairs — which
covers globals, locals, parameters and struct members alike — plus `#define`
constants, function signatures, and a small table of builtin return types. Only
`Simple_Audio_Bars` still fails, and only on `uint`/`int` mixing; it is an audio
visualiser and we feed no audio, so it is left alone.

**macOS has no true surfaceless or pbuffer GL surface.** `glutin`'s CGL backend
(checked against 0.31 and 0.32) rejects both outright —
`create_pbuffer_surface` returns `NotSupported`. The only surface CGL offers
is a window's. The renderer therefore builds one real, one-pixel `NSWindow`
via `objc2-app-kit`, never orders it onto the screen, and attaches the GL
context to its content view — see `render/gpu.rs`.

---

## 7. Seamless looping — superseded

**No longer a goal.** This section was about cutting a finite exported video
at a seamless loop point, for some other wallpaper app to play on repeat. Now
that this app plays the Scene live off wall-clock `g_Time` (§14), there is no
finite file to loop at all — periodic effects just keep going. Kept for the
record in case a bounded export is ever wanted again (e.g. sharing a clip).

Effects are periodic in `g_Time`, but with unrelated periods — in the sample,
`shake` at `speed 1.0`, `foliagesway` at `speeduv 1.5`, `lightshafts` at
`rayspeed 0.15`. A naive common multiple could be minutes long, and any
noise-driven effect may not be periodic at all.

Three strategies, in order of preference:

1. **Empirical loop search.** Render a candidate window, then find the frame
   whose image best matches frame 0 (perceptual hash or MSE), and cut there.
   Search within a target range (say 5–30 s) and pick the best residual.
2. **Analytic period.** Derive each effect's period from its speed uniforms and
   rationalise to a bounded common multiple. Exact when it works; fails on
   noise-based effects.
3. **Crossfade fallback.** If the best residual is above a threshold, blend the
   tail into the head over a short window. Always works, slightly soft at the
   seam.

**Plan: (1) with (3) as automatic fallback**, and (2) later as an optimisation
where it applies. Report the achieved seam error to the user so a bad loop is
visible rather than silent.

---

## 8. Export

### Still PNG
Render one frame through the full pipeline at a chosen `--time` (default 0) and
write it. Also keep a "base image only, no effects" mode — that already works
today and is the fastest path to a usable wallpaper.

### Video export to a file — superseded
**No longer a goal**, for the same reason as §7: nothing needs to hand a
finished mp4 to some other player once this app plays the wallpaper itself.
`export::video`'s encoder machinery isn't going away — the live desktop
backend still wants it to decode and loop a Video-type wallpaper's source
file (§14.2) — but *producing a new video file as the deliverable* is not a
phase anymore. Kept for the record below.

Defaults aimed at maximum compatibility with ordinary wallpaper apps: H.264,
`yuv420p`, `+faststart` mp4. Offer HEVC/VP9 as opt-in.

**Render at output resolution, not source.** The sample's base texture is
7680×4320; rendering a 1080p video at 8K and downscaling wastes enormous GPU
memory and time. Scale the base image once at load.

Audio: the sample carries three FLAC tracks. Most wallpaper apps ignore audio —
make muxing opt-in, off by default.

---

## 9. Web wallpapers

Built otherwise than planned here: they play live in the system's own browser, on Windows so far, and are not captured (§4.53).

1. Detect `type: Web`; find the entry HTML in the unpacked package.
2. Serve the unpacked directory over a local static HTTP server (`tiny_http` or
   `axum`) — `file://` will trip CORS for many wallpapers.
3. Drive headless Chrome via CDP (`chromiumoxide`) at the target resolution.
4. Capture frames. Prefer **`Emulation.setVirtualTimePolicy`** over wall-clock
   screenshots: it advances page time deterministically, giving exact frame
   pacing and reproducible output — the same property that makes the Scene
   renderer tractable.
5. Hand frames to the live desktop backend (§14) the same way the Scene
   renderer does, rather than to an export/encode stage (§7, §8 — superseded).

Expect to stub WE's JS API (`window.wallpaperPropertyListener`,
`wallpaperRegisterAudioListener`, and friends) or wallpapers will error on load.

---

## 10. CLI shape

Built:

```
wallpaper-engine info     <wallpaper-dir>
wallpaper-engine export   <wallpaper-dir> [OPTIONS]
wallpaper-engine shaders  <wallpaper-dir> [OPTIONS]
wallpaper-engine simulate <wallpaper-dir>   # Scene only; opens a live window

  --out DIR              parent directory for the wallpaper's own output
                         folder (default: the current directory), named
                         after its title
  --png-only             skip the video; write only the requested --frame(s)
  --frame SECS           export a still at this timestamp; repeatable
  --resolution WxH       default: keep the source resolution
  --fps N                default: keep the source rate
  --duration SECS        trim to this length
  --audio                keep the audio track (default: drop it)
```

`unpack` and `tex` remain as debugging subcommands, alongside `shaders`.

**Deviation from the original sketch:** the default resolution keeps the source
rather than forcing 1920 wide. For a video wallpaper that default would
re-encode a finished 4K file down to 1080p unasked, which is both lossy and
slow; the scene renderer will want the opposite default and can set it itself.

**Deviation, second round:** a video export writes only the video by default —
no automatic still. The wallpaper already contains a finished loop, so there
is no single frame more canonical than any other to default to; `--frame` (or
several) opts in explicitly. Each wallpaper's output also lands in its own
folder named after its title rather than stem-named files in a flat directory,
since a `--out` used across many exports would otherwise collide or blur
together. Titles carry `/`, `|` and other filesystem-hostile punctuation, so
the folder name is sanitized, not the raw string.

**Deviation, third round:** for a Scene wallpaper that runs the effect chain
(§4.5), `--frame` now means something different than for Video — it is the
`g_Time` the chain renders at (first value if several are given), not a seek
into an existing file. `--png-only` stays moot there: Scene has never had a
video path.

Still to add:

```
  --no-effects           export the base image only, skip the renderer
  --we-assets PATH       read real common*.h from a WE install (fallback)
```

---

## 11. Phasing

Each phase ships something independently useful.

| Phase | Deliverable | Risk |
|---|---|---|
| ~~**1. Type routing + Video passthrough**~~ | **Done.** `project.json` parsing; Video wallpapers export with no rendering at all | Low |
| ~~**2. Scene model + still export**~~ | **Done.** serde types for scene/effect/material; correct-resolution base PNG | Low |
| ~~**3. Shader pipeline**~~ | **Done** for the one-image-layer shape: preprocessor, shim, headless glow/glutin context, the full effect chain per `--frame` timestamp. Verified deterministic (byte-identical re-renders) and animated (distinct frames at t=0 vs t=30 on `scene_example1`). Multi-layer/particle scenes (`scene_example2`) still fall back to the effect-free composite | **High**, now landed |
| ~~**3.5. Live simulator**~~ | **Done.** `simulate` plays the same compiled chain in a real window at wall-clock speed instead of one still per run (§4.6). Only `g_Time` is live — no mouse/audio/daytime input yet | Low |
| **3.6. Multi-layer scenes** | Per-layer effect chains, keyframe animation, particle systems, blend modes (§4.7) — the shape `scene_example2` needs, still falls back to the static composite today | High |
| **4. Web capture** | Local server, headless Chrome, virtual-time frames | Medium |
| **5. Desktop wallpaper backend + Tauri front end** | Borderless desktop-level window, multi-monitor, live control channel, library UI (§14) | High |

Scene video export (rendering a `g_Time` sweep to an mp4 via `export::video`,
for some *other* wallpaper app to play) is dropped: the goal is now this app
playing the wallpaper live, so a Scene never needs to be baked to a video file
at all. `export::video` itself is not going away — phase 5 still wants it for
Video-type wallpapers' live desktop loop (§14.2) — only the "export a finished
video" phase built around it is gone.

Phase 3 is the project. Phases 1–2 are worth doing first anyway because they
are cheap, they cover a lot of real wallpapers, and they build the scene model
that phase 3 consumes.

---

## 12. Verification strategy

The container work was validated by diffing against an independent
implementation and confirming exact byte accounting. The renderer needs an
equivalent standard, because "looks about right" is not a test.

- **Shim correctness:** golden-image diff, our shim vs. real WE headers.
- **Parameter binding:** assert the parsed uniform↔material table against the
  shader annotations, per effect.
- **`mul` convention:** a dedicated test — this is a silent-corruption bug.
- **Determinism:** rendering frame `n` twice must be byte-identical.
- **Loop quality:** report seam error as a number, not a vibe.
- **Regression corpus:** a set of wallpapers with known-good output frames.

---

## 13. Risks and open questions

| Risk | Impact | Mitigation |
|---|---|---|
| Shim semantics diverge from real `common.h` | Wrong output, subtly | Golden-image diff; `--we-assets` escape hatch |
| naga GLSL frontend too limited | Blocks phase 3 | Fall back to glslang→SPIR-V |
| Effect long tail (WE ships ~40 built-ins) | Coverage gaps | Data-driven binding means most work unchanged; fill helpers on demand |
| Non-periodic effects | Visible loop seam | Crossfade fallback, report seam error |
| Scene features beyond image+effects (particles, puppet warp, audio-reactive, 3D models) | Out of reach | Detect and report clearly rather than rendering something wrong |
| 8K textures | GPU memory | Downscale at load to output resolution |
| WE JS API surface for Web | Web wallpapers fail to load | Stub incrementally against real wallpapers |

**Open:** the corpus is six wallpapers — two scene, two video, two web. Enough
to have built and checked the router against, not enough for phase 3: only two
are scenes, and one of those needs particle systems (see below). More scene
wallpapers covering varied effects are needed before phase 3 can be called done.

**Scope gap found in the corpus.** The second scene sample is not the shape
this plan was written against. It has 12 objects — nine layered images with
per-object effects, one carrying 13 — plus two particle systems (`Fireflies`,
`Ember`) and an audio object. Particle systems are visible motion, so skipping
them changes the output rather than merely simplifying it. Decide before phase 3
whether they are in scope or a documented gap.

**Oversized web wallpapers were declined while the goal was a recording; they play live now (§4.53).** One sample is 3.1 GB
with `"oversized": true`: 167 background stills, 15 music videos, 689 MB of
audio, driven by a `data.json` playlist. There is no canonical frame to capture
— a recording would catch whatever track happened to be playing. The router
rejects these with a clear message instead of producing something wrong.

**Legal:** WE's shader headers and engine assets are not redistributable. The
shim is our own work; `--we-assets` reads the user's own install. Output is the
user's own purchased content, converted for personal use.

---

## 14. Desktop wallpaper backend + Tauri front end

**New goal, layered on top of the exporter.** Rather than exporting to a file
and importing that into some other wallpaper app, run this engine itself as
the wallpaper: keep `simulate`'s GL renderer, but instead of a titled window,
attach it to a borderless window pinned at `kCGDesktopWindowLevel` (macOS'
own desktop-picture layer, one below desktop icons), so a Scene or Video
wallpaper plays live, continuously, as the actual desktop background — the
way Wallpaper Engine itself works on Windows. A Tauri app then becomes the
control surface: pick a wallpaper from a library, tweak its live parameters,
assign wallpapers per monitor.

### 14.1 Two halves

- **Backend (Rust, extends this crate).** A long-running process that owns
  one GL-rendered desktop window per monitor and keeps it in sync with
  whatever the user has selected. Reuses `scene::render`, `render::pass`,
  `render::gpu`, and `simulate.rs`'s redraw loop almost unchanged — the work
  is new window plumbing, not new rendering.
- **Front end (Tauri).** A webview app for the parts WE's own UI covers:
  library browsing with thumbnails, a settings panel per wallpaper (its
  `project.json` user properties), per-monitor assignment, autostart.

### 14.2 What's missing to get there

Everything below is new; `simulate.rs` today only proves the GL rendering
loop works, not any of the "act like a real wallpaper" behaviour:

| Gap | Why `simulate.rs` doesn't already cover it |
|---|---|
| **Desktop-level window** | `open_window` makes an ordinary titled, focusable `NSWindow` at the default level. Needs a borderless style mask, no title bar, window level set to `kCGDesktopWindowLevel` (or `kCGDesktopIconWindowLevel - 1` to sit under icons), `ignoresMouseEvents` so desktop clicks pass through, and `.canJoinAllSpaces`/`.stationary` collection behaviour so it doesn't scroll away with Spaces or get picked up by Mission Control/Cmd+Tab. |
| **Runs with no Dock icon** | Needs `LSUIElement` (agent app) so it doesn't show a Dock icon or app-switcher entry — it's a background service, not an app window. |
| **Multi-monitor** | `simulate` opens exactly one window on the default display. A real backend needs one window per `NSScreen`, independently sized, reacting to displays connecting/disconnecting/resolution changes. |
| **Live Video playback, not just Scene** | The GL desktop window only has a renderer for Scene's effect chain. Video-type wallpapers have no live-playback path at all yet — only `export::video`'s file-to-file transcode. Playing one as a live desktop background needs a decode-and-blit loop (e.g. `ffmpeg-next` decoding into a texture) alongside `EffectChain::render`. |
| **A control channel** | The CLI today is one-shot: run, do one thing, exit. A background renderer the Tauri UI can drive live (switch wallpaper, drag a slider, pause) needs a persistent process with some IPC — a local socket, or Tauri's own command bridge — that doesn't exist yet. |
| **Persisted state** | Which wallpaper is active per monitor, per-wallpaper property overrides, and any autostart-at-login flag all need saving and reloading — no config file exists yet. |
| **A library view** | `info` reports on one wallpaper at a time. Nothing today scans a folder of many wallpapers and produces a browsable list with a thumbnail, title, and type — the data the front end's picker needs. |
| **Idle/foreground courtesy** | WE pauses rendering when a window is fullscreen over it or the machine is on battery, to avoid burning GPU for nothing. Nothing like that exists — today's renderer always runs full tilt. Not blocking for a first version, but expected of anything calling itself a wallpaper engine. |
| **The Tauri app itself** | No front-end project exists yet — a from-scratch scaffold, wired to the backend however the control channel above ends up shaped. |

### 14.3 Open architecture question (decide before starting)

Tauri's own backend *is* Rust, which raises a real fork: does the GL desktop
renderer run **inside the Tauri process** (one binary, no IPC, but the
renderer's lifetime is tied to the UI app running), or as a **separate
background daemon** the Tauri UI merely talks to over a socket (renderer
survives the UI quitting — matching how WE itself behaves: quitting its
control UI leaves the wallpaper running)? This changes the shape of §14.2's
control-channel item and is worth deciding deliberately before writing code,
not defaulting into one.

**Decided: a separate background daemon**, for the reason the question already
names — quitting the control UI must not take the wallpaper down with it, which
is how Wallpaper Engine itself behaves. Nothing in §14.4 commits to it yet: the
renderer is still a one-shot subcommand, and the daemon is the next piece.
The front end will be scaffolded with **pnpm**.

---

### 14.4 The desktop window

The first row of §14.2's table. `desktop` is `simulate` with a different window
around it — same event loop, same `open_gl_window`, same frames — so the split
is a `Presentation` (`desktop.rs`) threaded through, not a second renderer.
What actually differs is five AppKit properties and an activation policy:

| | why |
|---|---|
| level `kCGDesktopIconWindowLevel − 1` | above the desktop picture, below the icons. `kCGDesktopWindowLevel` itself is the Dock's own picture window's level, and ordering against it would be luck. |
| `ignoresMouseEvents` | clicks, drags and rubber-band selections belong to the desktop under it. |
| `CanJoinAllSpaces \| Stationary` | one wallpaper on every Space, and it does not slide when they do. |
| `IgnoresCycle` | keeps it out of Cmd-Tab and Mission Control. |
| `hasShadow: false` | a full-screen window at the bottom of the stack has nothing to cast onto. |
| `ActivationPolicy::Accessory` | LSUIElement at runtime: no Dock icon, no menu bar. Set on the event-loop *builder*, because it is a property of the application and winit will not take it afterwards. |

**It reports the level back rather than echoing what it asked for**, because
AppKit silently clamps a level it will not honour and that failure would
otherwise look exactly like success. On a 15-inch MacBook Air (M3) it prints
`window level -2147483604 (icons sit at -2147483603)` — honoured exactly — with
`scene_example2` at 55 fps (cpu 3 ms, upload 1 ms, gpu 3 ms).

**And the frame in that same line found a defect.** It read `1710x1107`, which
is right — that machine runs a scaled mode whose framebuffer is 3420x2214, so
the screen is **aspect 1.545, not 16:9**. `fit_scale` took the tighter of the
two ratios, as it has since §4.18, and rendered 3420x1924; `blit_to_screen`
then centred that in a 2214-tall window. A **145-point black bar above and
below the wallpaper** — correct for a window the user sized, and not a thing a
desktop background may ever do.

So the fit is now a choice, `pass::Fit`, and it has to be made in both places
at once:

| | window (`Contain`) | background (`Cover`) |
|---|---|---|
| scale | tighter ratio, 0.891 | looser ratio, 1.025 |
| renders | 3420x1924 | capped at 1.0 → 3840x2160, the authored canvas |
| on screen | 3420x1924 centred, bars | 3936x2214, overflowing ±258 px |

Picking the fit at the blit alone would have been worse than the bar: the
target would still be 3420x1924 and then magnified 1.15x to cover, so the
wallpaper would be *blurrier* than the letterboxed one it replaced. Hence
`render_resolution` takes the fit too.

The `Cover` scale being above 1.0 is what it costs. `scaled_resolution` caps at
1.0, so the background renders the full 4K canvas where the window rendered
79 % of it, and `scene_example2` goes **55 fps → 47 fps** on the same machine
(cpu and upload unmoved at 3 ms and 1 ms; it is all GPU). That is §4.23's
measured trade paid in the other direction, and on this screen it is not
optional — the alternative is a black bar.

This is one window on the primary monitor. Multi-monitor, the control channel,
live Video playback, persisted state, the library view and idle courtesy are
all still §14.2's table — §14.5 takes the last of those.

---

### 14.5 The frames nobody sees

§4.16 split the live frame into `cpu`, `upload` and `gpu` and that split was
enough to find what it was looking for. It is not enough for a wallpaper, and
the reason is a measurement bug: **`gpu` only times *issuing* the commands.**
GL is asynchronous, so the work itself lands somewhere else entirely, and on
`scene_example2` at the background's 4K the two together named 12 ms of a 23 ms
frame. Half the frame was unattributed.

Closing it took three more buckets — `present` (the gap between the last chain
draw and `swap_buffers`), `swap`, and `loop` (the frame period minus all of
`redraw`) — after which the numbers add up:

```
48 fps  (cpu 4.1, upload 1.3, gpu 2.9, present 12.1, swap 1.7, loop 0.3 ms)
```

**`present` is not the blit.** It looks like it should be — it brackets exactly
one full-window textured quad — and `sized` was split out first to clear
`inner_size()` of suspicion (0.0 ms, every frame). What settles it is holding
the blit's own output fixed at the window's 3420x2214 and shrinking only the
*scene* behind it:

| `--scale` | scene renders | fps | cpu | gpu | **present** | swap |
|---|---|---:|---:|---:|---:|---:|
| 1.0 | 3840x2160 | 48 | 4.1 | 2.9 | **12.1** | 1.7 |
| 0.5 | 1920x1080 | 117 | 0.7 | 1.3 | **0.7** | 5.8 |
| 0.25 | 960x540 | 120 | 0.6 | 2.5 | **0.4** | 4.7 |

The blit is byte-for-byte the same draw in all three rows and its cost moves by
30x, so `present` is not fill — it is the driver blocking at the first touch of
the default framebuffer while the GPU finishes the scene queued behind it. That
is the real GPU number, and `gpu` never was.

*Which of the two it lands in is per-scene — and even per-moment — so they have
to be read together.* `scene_example8` settles at the opposite shape,
`gpu 55.4, present 0.1`, because its forty particle systems fill the driver's
queue during submission and block there instead. The same run shows the block
migrating as it warms: `gpu 45.4, present 7.7` early against `gpu 55.4,
present 0.1` late, with the sum unmoved at ~53–55 ms and the frame rate unmoved
at 17–18 fps. The sum is what means anything; neither half alone does.

**And the second column is the actual finding: 120 fps on a 60 Hz panel.**
`set_swap_interval(Wait(1))` is called and does not bind here, so the renderer
was free-running at twice what the display can scan out. Every other frame was
built at full cost and discarded before it was ever shown. Three things follow
from that, and none of them cost a visible pixel:

- **Cap the rate in the loop**, since vsync will not. `ControlFlow::WaitUntil`
  genuinely sleeps the thread where `Poll` returned straight into another
  wasted frame. Default is the display's own `refresh_rate_millihertz`, which
  is why this is not a quality setting — `--fps 0` opts back out.

  | cap | fps | work/frame | sleep | busy |
  |---|---:|---:|---:|---:|
  | none | 119 | 8.2 ms | 0.0 ms | **98 %** |
  | 60 (default) | 56 | 8.5 ms | 9.5 ms | **47 %** |
  | 30 | 29 | 7.0 ms | 26.9 ms | **21 %** |

  Per-frame work is unmoved across all three — the cap removes frames, not
  speed — so the busy fraction is the whole story, and it halves for free.

- **Stop entirely when the window is occluded.** `WindowEvent::Occluded` is
  `windowDidChangeOcclusionState:` underneath, which is exactly the question a
  wallpaper wants answered: is any of me visible? A maximized window over the
  desktop, another Space, a sleeping display all say no, and a wallpaper nobody
  can see should cost nothing at all rather than 47 % of a GPU. `g_Time` stays
  on the wall clock, so what comes back on resume is the frame the scene would
  have reached anyway — there is no state to rewind.

- **Do not clear what is about to be overwritten.** `blit_to_screen` cleared the
  whole window every frame; under `Cover` (§14.4) the quad then covered every
  pixel of it. The clear is now conditional on the fit actually leaving a bar,
  tested on the extents rather than the offsets so integer halving cannot hide
  an odd uncovered column.

**What this does *not* do is make a GPU-bound scene faster.** `scene_example2`
at the background's full canvas sits at 48 fps with the cap never binding, and
`scene_example8` at 17 fps is still §4.17's overdraw — 35 fog and smoke systems
whose sprites each cover most of a 4K canvas. For those the only lever is
drawing fewer pixels, which is why `SIMULATE_SCALE` is now also `--scale`: it
is the difference between a wallpaper that runs and one that does not.

| `scene_example8`, background | fps | gpu |
|---|---:|---:|
| full canvas | 17 | ~55 ms |
| `--scale 0.5` | **49** | ~17 ms |

A 2.9x for a half-resolution render, and it is a real cost in sharpness rather
than a free win — which is exactly why it is a flag and not a default.

**Both rows are settled figures, and taking them early gets them wrong.** The
half-scale run reads 55 fps for its first ten seconds and only falls to 49 after
about fifteen — this is §4.16's climb, the particle population filling to
`maxcount`, and it applies to the frame rate exactly as it applied to the CPU
cost. An earlier draft of this section recorded 53 fps from the first two
samples. Read `scene_example8` after 20 seconds or not at all. The
structural fix that would not cost sharpness is still the one §4.17 named:
merge a run of consecutive particle layers into one reduced-resolution scratch
composited once. `scene_example8`'s 41 particle objects fall into runs of 29, 1,
6 and 4, so the big run would collapse to a single composite.

---

### 14.6 A wallpaper renders the screen, not the canvas

§14.4 gave the background a `Cover` fit and left the *sizing* alone: the render
target stayed a uniform scale of the authored canvas, capped at 1.0, and the
blit stretched it to cover. On the 3420x2214 screen that meant rendering
3840x2160 and magnifying it 1.025x, of which 516 columns were then cropped off
the window's edges. Both halves of that are waste — the magnification throws
away sharpness, and the cropped columns are pixels rendered in full and
discarded.

**So the background now takes the screen as its target and crops the canvas to
it.** `compose::Framing` says which: `Whole` keeps the canvas and lets the
caller letterbox (the window, and `export`), `Cover` scales the canvas by the
*looser* ratio and offsets the origin so the target is a crop of it. The offset
lives in `Canvas` and is subtracted once, in `to_pixels`, which is the single
seam every layer rect, particle placement and puppet rectangle already passes
through — nothing else changed.

| `scene_example2` background, 3420x2214 screen | §14.4 | now |
|---|---|---|
| render target | 3840x2160 | **3420x2214** |
| pixels | 8.29 Mpx | **7.57 Mpx** (−9 %) |
| blit | upscale 1.025x | **1:1** |
| off-screen canvas rendered | 516 columns | **none** |

**Verified as a transform, not an impression.** The background's frame should be
exactly the window's frame scaled by 2214/2160 and cropped 258 px off each side,
and it is: dumping both modes at `SIMULATE_TIME=2.6` and applying that predicted
transform to the window's gives **34.2 dB** against the background's, where the
same comparison without the crop — the naive stretch — gives **15.8 dB**. An
integer shift search around the predicted 258 px peaks sharply at it and falls
5 dB within two pixels either side, so the offset is right rather than merely
close. The residual at the peak is not error: the background renders its chains
and particles natively at 2214 rows where the comparison image is a lanczos
upscale of 1924, so it holds detail the prediction cannot.

**The frame rate does not move: 48 fps before, 47 after.** Worth stating plainly
because it is the thing one would expect 9 % fewer pixels to buy. It does not,
because the frame is not purely fill-bound — the per-layer chains carry
per-pass costs that do not scale with area. What the change actually buys is
sharpness and the end of rendering off-screen work, and the honest summary is
that it is strictly better rather than measurably faster.

**`--scale` gives up the crop**, in both modes, because `SIMULATE_SCALE=1` has
to keep meaning "the authored canvas" for §4.22's comparison method to hold.
An explicit scale is therefore a fraction of the canvas, rendered whole, and
covered by the blit the way §14.4 did it. That is a deliberate asymmetry
between the default path and the override, and it is the one place the two
disagree.

### 14.7 Target: 60 fps on the majority of scenes

**Goal.** `simulate` and `desktop` should hold 60 fps on most library scenes on
this machine (Mesa, Iris Xe, a 2560x1600 display), at the default resolution —
not only with `--scale`. Wallpaper Engine itself runs these scenes at 60 here.

**Where it stands** (2026-09-29, one scene at a time, default resolution):
Summer Miku (3484246124) 11–37 fps, `scene_example4` 16–18, `scene_example7`
17–28. In every case the fps line shows `cpu` under 1 ms and `swap` at 30–90 ms:
the frame is GPU-bound now (§4.16–4.17 moved the particle cost off the CPU),
and the GPU work is only waited on at the swap.

**First, measure it per layer.** The fps line cannot say *which* layer or pass
costs the time. Wrap each layer's chain and composite in GL timer queries
(`GL_TIME_ELAPSED`, GL 3.3 core) and report the top few under `SIMULATE_TRACE`;
then run a library-wide sweep (every scene for ~10 s, median fps and the most
expensive layer) so the work is ranked by payoff, the way §4.32 ranked fidelity.

**Levers to try, in rough order of expected payoff:**

1. *Don't redraw what did not change.* A static image layer's chain re-runs every
   frame even when none of its passes reads `g_Time` or a scripted/keyframed
   uniform. Cache its output once and composite the cached texture.
2. *Chain resolution.* Chains run at the layer's size in display pixels, and
   blur/glow chains (`blurprecise`, `godrays`, bloom) at full size are the likely
   bulk. WE sizes some passes down (`_downsample` targets); check we honour every
   pass's own target scale, and consider rendering expensive chains below display
   resolution and upscaling.
3. *Composition layers.* They copy the frame beneath each frame, and since
   c2c1de8 a large one keeps its whole rectangle (up to 4x the canvas) — correct,
   but possibly expensive (`scene_example4`'s clouds). Measure; if it matters,
   render only the visible part while keeping the texture coordinates of the
   whole (a texcoord sub-range) instead of allocating the full target.
4. *Per-frame uploads.* Puppet warps, video frames and text redraws upload
   textures every frame; puppets still warp on the CPU (§4.32's GPU mesh pass
   would fix both the cost and the effect-order bug).
5. *Pacing.* Confirm `--fps` defaults to the display rate with vsync so no GPU time
   is spent on frames the display drops, and that an occluded window stops (§14.5).

**Done when** a library sweep shows at least half the scenes at a median of
60 fps or better at the default resolution, with none of §4.32's fidelity
numbers made worse.

**Measured against WE on the same GPU** (2026-10-01). The "WE runs these at 60"
above was not a like-for-like figure: the DXVK log shows WE under Proton on the
RTX 3060, while `simulate` renders on the Iris Xe. `tools/we_bench.py` pins both to
the Iris Xe (`DXVK_FILTER_DEVICE_NAME`, the Mesa EGL vendor file), plays them on
the same headless output at the same size and cap, and reads WE's frame rate from
Wine's `fps` trace channel and each process's render-engine time from DRM fdinfo.
At the canvas fitted in 2560x1600 (this panel), 60 fps cap, WE at its own settings
(`fps` 60, medium preset):

| scene | WE fps | WE GPU | ours fps | ours GPU | ours uncapped |
|---|---|---|---|---|---|
| ex1 ATRI (8K) | 41 | 88% | 60 | 27% | 240 |
| ex2 | 60 | 74% | 60 | 42% | 125 |
| ex3 Hope | 60 | 41% | 60 | 28% | 237 |
| ex4 Into the night | 60 | 47% | 60 | 48% | 149 |
| ex5 | 60 | 43% | 60 | 38% | 237 |
| ex6 Rainy Day (1080p canvas) | 60 | 73% | 60 | 51% | 124 |
| ex7 Magic-Hat | 24 | 92% | 60 | 81% | 66 |
| ex8 Matte Clouds | 38 | 89% | 50 | 93% | 50 |
| 3484246124 Summer Miku | 52 | 85% | 60 | 45% | 124 |
| 2582765611 No Game No Life | 38 | 88% | 60 | 67% | 77 |
| 3340707146 云天 | 20 | 92% | 56* | 92% | 55* |
| 2978198116 Shanghai | 58 | 86% | 60 | 43% | 132 |
| 3689822347 MyGO (4K60 video) | 60 | 27% | 60 | 34% | 238 |

(* after the masked-pass change; 37 in the run the rest of the table comes from.)
On the same GPU we are at or above WE's frame rate on every scene, and spend less
GPU time per frame on all but ex4 (equal) and the video scene; WE's CPU is 0.1 core
throughout.

**What it took.** `SIMULATE_PROFILE` (GPU timestamps per layer span, CPU per
layer) and a library sweep with `we_bench --only ours` found the slow scenes;
none of the five levers above was the first problem, and two things were bugs:

- *Wayland has no primary monitor.* `primary_monitor()` was always `None` on
  Linux, so `simulate` rendered the full authored canvas (ex1's is 7680x4320) and
  never applied the refresh cap: that is what the 11–37 fps above measured.
- *Pacing* drifted to 59 fps against a 60 cap (each gap measured from the last
  frame's start); frames now sit on a fixed grid.
- *Puppets* re-rasterized on the CPU, 27 ms of Rainy Day's frame plus a 24 MB
  upload; now skinned on the GPU into the same padded texture (55 dB against the
  CPU raster, edge pixels only). Rainy Day 33 → 60.
- *Hidden layers* did all their work: two day/night scenes decoded five 4K
  videos a frame to show one. A layer hidden or at zero alpha now skips its
  refresh, chain and composite unless another chain samples it; a video that
  falls behind seeks. 19 → 60 and 14.5 → 60 fps.
- *Videos* decoded on one thread and were scaled to RGBA by swscale on the CPU,
  for 3689822347 into a 4920x2767 layer (54 MB a frame). Frame threading, and the
  4:2:0 planes converted on the GPU with swscale's matrix choice (709 when tagged,
  601 otherwise): 5 cores → 0.85, 55 → 60 fps.
- *Particles* rolled every slot (625,000 for No Game No Life's `count` of 25) and
  re-integrated every live particle from birth each frame. Only slots inside the
  longest lifetime are rolled now (pixel-identical), and `simulate` resumes each
  particle from a per-layer cache on a fixed 1/60 s grid (cold = warm, bit for
  bit; no WE-capture score moved). No Game No Life 5.8 → 1.0 cores, Shanghai
  3.4 → 1.5.
- *Chains*: one that reads no `g_Time` over a still image is drawn once (93
  chains in 29 scenes); a still layer's chain runs at WE's effect resolution, its authored size (§4.40),
  and is stretched, as WE does (ex8's cloud chain 5.8 → 1.3 ms, ex8 39 → 51 fps at
  1440p, WE-capture scores unchanged to 0.01 dB); a masked stock `waterwaves`/
  `twirl` pass over a still base redraws only inside its mask's bounding box
  (pixel-identical; 3340707146 38 → 56 fps at 1440p).

**Where the library sits** (8606f86, every scene, ours alone, canvas fitted in
2560x1600): 82 of 86 hold 60 fps, the median
scene would run at 167 uncapped, and the median process uses 0.16 of a core (3
scenes above one core, none above 1.6). The four below 60, all GPU-bound: ex8 52,
3358871872 54, Dome 56, 3340707146 56. §14.7's done-when is met.

**Still open:**

- ex8 (Matte Clouds) is GPU-bound at 1440p: its `POST` composition layer runs six
  `waterwaves` and an `edge_glow` over the whole frame every frame, and
  `MAIN`'s three `waterflow` passes. A composition base changes each frame, so the
  masked-pass trick does not apply; a ping-pong of two buffers seeded with the
  base would, at the price of two copies.
- `simulate` defaults to the display's refresh rate, which on this 240 Hz panel
  is 4x WE's default; whether a wallpaper should cap at 60 by default is a
  product decision, not yet taken.
- The masked-pass whitelist is two shaders; `shake`, `waterflow` and
  `foliagesway` are the next candidates, each needing its own identity check.

### 14.8 The library UI

The "library view" and "Tauri app" rows of §14.2, first cut, in `ui/`. It is a browser and a
launcher only: it scans what WE itself would list (Workshop content in every Steam library, WE's
`myprojects` and `defaultprojects`), shows each wallpaper's preview, tags and why it cannot play,
and spawns `simulate` in its own process — so a scene that crashes the renderer cannot take the
browser down, the same separation §14.3 decided for the daemon. The desktop mode is left out on
purpose until the daemon exists; launching it from the UI today would tie the background to the
UI's lifetime, the thing §14.3 rules out.

What WE lists is less than what is on disk. Steam keeps every account's Workshop items in one folder, and WE shows only
the signed-in account's (`subscribedby` in `appworkshop_431960.acf`, which can name several); `category: Asset` items
belong to the editor; and `defaultprojects/visibility.json` says which bundled wallpapers the user has hidden. On the
Windows machine that took 174 entries down to 117: Steam's own subscription list for the account has 120, one not
downloaded and two assets. A dropdown beside the sort order brings the other accounts' back ("All accounts", 153).

Open: no per-wallpaper property overrides yet (§14.2, persisted state); unpacked scenes (`defaultprojects`, no `scene.pkg`) need the archive
layer to read a directory before they can play; the engine binary is found beside the UI or in the
repo's `target/release`, not yet shipped as a Tauri sidecar.

## 15. Next round: script-controlled animation, then the rest of §4.37's list

Agreed 2026-10-02: build real animation control in the script host first, then work down the open items
§4.37 left. Order below is the order to do them in. Every item is measured the way §4.37 was (WE capture vs
our dump, single frames at t = 3 s and 6 s), and the round closes with a sweep of every capture against the
build before it — §4.37's sweep is the baseline (132 frame pairs, 66 scenes).

### 15.1 Measuring: keep the helpers

§4.37 ran two throwaway helpers that should live in `tools/` before anything else:

- **`we_side.py <id> [t] [ENV=VALUE ...]`** — one frame of ours beside WE's capture at the same `g_Time`
  (reusing `we_compare`'s `scene_info`, `first_frame_time`, `decode`, `cover_crop`, `hide_our_windows`), a
  PSNR, and the startup report saved beside it with `SIMULATE_LAYERS=all` so the roster indices are in hand.
  Extra `ENV=VALUE` arguments pass through, which is how a layer was isolated (`SIMULATE_LAYERS=6`) and
  traced (`SIMULATE_TRACE=1`). `BINARY=` picks the build. Note `SIMULATE_LAYERS=1` means "layer 1 only",
  not "print the roster" — use `all`.
- **`we_sweep.sh <label> <binary>`** — `we_side` at t = 3 and 6 over every Scene capture, one line per frame,
  and a summary that lists every pair that moved more than ±0.3 dB. Build the baseline from `HEAD` in a
  detached worktree with its own `CARGO_TARGET_DIR`.

Run them one at a time: each one adds Hyprland window rules and ends with `hyprctl reload`, so two at once
can strip the other's hiding rule and put a `simulate` window on the user's screen.

### 15.2 Script-controlled animation — done (§4.38)

**What scripts reach for.** 19 library scenes call the animation API; 76 values in 18 scenes carry *both* a
script and a keyframe track. Three different things sit behind it:

| call | what it is | calls in the library |
|---|---|---|
| `thisObject.getAnimation()` (also `shared.CAniClass(thisObject…)`) | the keyframe track of the very value the script drives | 83 |
| `thisLayer.getTextureAnimation()` | a sprite-sheet texture's frames | 25 |
| `thisLayer.getAnimationLayer(name \| index)`, and scripts on `animationlayers[i].visible`/`rate` whose `thisObject` *is* the layer | a puppet clip | ~28 |
| `thisLayer.getAnimation()` / `getAnimation("LogoShake")` | the layer's own timeline | 11 |

Methods used, by scenes: `stop` 12, `play` 10, `duration` 8, `setFrame` 6, `rate` 5, `frameCount` 4,
`getFrame` 4, `addEndedCallback` 3, `blend` 3, `isPlaying` 2, `pause` 2, `removeFrameCallback` 2,
`playSingleAnimation` 1. Today all of it is a stub (`scripting.js`, `animation()`: `frameCount: 1`, no-op
methods), which is what kills 3497488774: its Noeru Script Library (NSL 1.4.0) builds a
`ContinuousAnimation` per value, keys events to frame 0 and to `ani.frameCount`, and throws "An event needs to
be bound to the last frame" when the stub says the clip is one frame long. 23 of its 26 failures are that, or
fall out of it. Its tracks are `mode: single`, `startpaused: true` — they hold still until a script plays them.

**Design.**

1. *Loader keeps both.* `hoist_property_scripts` currently gives a value with a script *and* a track to the
   script alone ("a value that carries a script as well is the script's"). Keep the track too, tied to the
   script binding, so the host can expose it as that script's `thisObject.getAnimation()`.
2. *One playback state per animation, owned by the script host.* For each track, puppet animation layer and
   texture animation: `{ name, fps, frameCount, mode, playing, frame, rate, blend, visible }`, seeded from the
   scene (`options.startpaused`, `options.mode`, `options.length`/`fps`; the clip's frame count and fps from
   `puppet.rs`; the texture's frame table). `play/pause/stop/setFrame/getFrame/isPlaying/playSingleAnimation`
   edit it; `__we.begin(time, dt)` advances every playing one by `dt·fps·rate` *before* the updates run, wraps
   or holds by mode, and fires `addFrameCallback(frame, fn)` for each frame crossed and `addEndedCallback`
   on a `single` clip's last frame. `__we.state()` reports each animation's frame back with the layers.
3. *Rust samples at the script's frame, not the wall clock.* A track with a playback state is sampled at
   `frame / fps`; a puppet layer's clip at its state's time; a texture animation shows its state's frame.
   Values with no script keep today's behaviour (§4.31's tracks, `startpaused` honoured).
4. *Puppet clips need names and layering.* `puppet.rs` reads each clip's name and throws it away ("clip name,
   unused"); keep it, since `getAnimationLayer('眨眼')` looks clips up by name. And a puppet plays *all* its
   visible animation layers, not just the first (`model::visible_animation_layer`): a non-additive layer
   blends toward its pose by `blend`, an additive one adds its offset from its own frame 0. 3492627662's
   body plays two additive layers; 3490034653's `手` plays a non-additive and an additive one.
5. *Attachments follow their bone.* With puppet time per frame, `Object::attached` becomes per-frame too:
   recompute the attachment point from the bone's world transform at the layer's current clip time, and feed
   it to `anchors_from` the way `simulate` already re-resolves the parent chain for scripts.
6. *`export` stays published.* The still path keeps today's static values; only the live path plays.

**Done when** 3497488774's script failures go from 26 to 0, its ground, stump and grass appear, and its clock
runs; every scene among the 19 that use the API is no worse in the sweep; and a scene whose tracks are
`startpaused` with no script still holds still.

### 15.3 ATRI's missing particles (3778592720) — done: the launch, the fades and `starttime` (§4.39)

Reported: at least one particle effect missing. The capture agrees in the one place it disagrees with us at
all: §4.37's motion map has tiles that move in WE and not in ours along the bottom edge, bottom-left and
bottom-right — exactly where the two `灰烬大` (`particles/presets/ember.json`) systems sit, at y ≈ −390, just
below the canvas, one of them mirrored (`scale -1.41 1.77`). So the rising embers are the first suspect.

The preset: `boxrandom` emitter at rate 10, maxcount 40; initializers `lifetimerandom`, `sizerandom`,
`colorrandom`, `turbulentvelocityrandom`; operators `movement`, `alphafade`, `turbulence`, `oscillatealpha`,
`sizechange`; one sibling child, `emberglow.json` (rate 1, maxcount 32, the large soft glow).
Steps: isolate each system (`SIMULATE_LAYERS=2`, `=3`) against the capture's bottom corners over several
seconds; count live particles (add a `SIMULATE_TRACE` line per system: alive, spawned, culled); check the
emitter's placement below the canvas (sign of y, the negative x scale), and whether particles are culled as
they start off-canvas; then `turbulentvelocityrandom`'s direction and magnitude.

### 15.4 Rain that draws nothing (3749558337) — done but for the rope streaks (§4.38)

The shared thing was the `REFRACT` combo, not the emitters or `flags`.

Four rain systems render nothing on their own (`SIMULATE_LAYERS` per layer gave the clear colour), while the
same scene's splashes and fog do: `Rain downpour` (`sprite`, `sphererandom` at 25000, `oscillateposition`,
`flags 7`, instanceoverride rate 5 alpha 0.5, visible by `rainonoff1`), `Rain_secondary` (`sprite`,
`boxrandom` 700, `Rain2.json`), `雨滴屏幕 4k` (`spritetrail`; startup says "rendered without an operator not
simulated"), `Rope Based Rain` (`ropetrail`). Two plain sprite systems failing points at something shared —
the material's texture, the emitter's placement, or `flags` — rather than the trail renderers. Same tracing
as §15.3; then compare against a scene whose rain works.

### 15.5 The overlay WE hides (3438699689) — done, the hypothesis held (§4.38)

Its HUD (play/pause/stop, frame lines, a compass) draws in ours and not in WE. The play/pause group hangs
under `可调整组合层` (650, `composelayer.json`) whose `opacity` pass is scripted to 0 while `shared.g == 0`.
Hypothesis: WE renders a composition layer's *children* into that composition, so its effects (the opacity)
apply to them; we draw children as ordinary layers after it. Check before building: survey how many library
composition layers have children and whether their captures support the hypothesis, then implement and sweep.
Separately, the compass (`XX`/`YY`, alpha `shared.g == 0 ? 0 : 1`) shows in ours although object 631 sets
`shared.g = 0` at load; find out why its alpha does not reach the layer.

### 15.6 Smaller residues from §4.37

- **3340796436**: the girl assembles but sits right of and larger than WE's; check `cropoffset`
  (−750.5, 7.5 on that model, which nothing reads) and the layer's parallax depth (0.6).
- **3492627662**: ~~the long hair strands at the left are missing~~ (done: a shader with a `main` per `#if` arm
  only got its writable inputs in the first); a speckled block of glyphs sits above the fan.
- **3498185307**: our bokeh blurs harder than WE's (its moon blurs, WE's does not), and the date text is
  smaller.
- **3516294127**: light shafts a little stronger and more iridescent than WE's (−0.5 dB): check which row of
  the 64×2 gradient is sampled and how the additive composite treats the rays' alpha.
- **3308867900**: the `TUESDAY` line and the date under the clock are missing.
- **3497488774**: −0.5 dB in the sweep after the shafts and pose changed; recheck once §15.2 lands.
