// Wallpaper Engine's SceneScript host, as far as the library's scripts reach.
//
// Each scripted value is its own module in WE; here it is a factory function, so its `let`s and `var`s stay
// its own. They share `shared`, the layers, `engine`, `input` and the clock. `__we` is ours: the Rust side
// registers scripts through it, steps it once a frame and reads the layers back.
'use strict';

(function () {
    const vectorArgs = (length, args) => {
        if (args.length === 1 && Array.isArray(args[0])) {
            return Array.from({ length }, (_, i) => Number(args[0][i] ?? args[0][0] ?? 0));
        }
        if (args.length === 1 && typeof args[0] === 'object' && args[0] !== null) {
            return [args[0].x, args[0].y, args[0].z, args[0].w].slice(0, length).map((v) => v ?? 0);
        }
        if (args.length === 1 && typeof args[0] === 'string') {
            const parts = args[0].trim().split(/\s+/).map(Number);
            return Array.from({ length }, (_, i) => parts[i] ?? parts[0] ?? 0);
        }
        if (args.length === 1 && typeof args[0] === 'number') {
            return Array(length).fill(args[0]);
        }
        return Array.from({ length }, (_, i) => (typeof args[i] === 'number' ? args[i] : 0));
    };

    const vectorClass = (names) => {
        const length = names.length;
        class Vector {
            constructor(...args) {
                vectorArgs(length, args).forEach((v, i) => { this[names[i]] = v; });
            }
            static fromArray(values) { return new Vector(...values); }
            toArray() { return names.map((n) => this[n]); }
            map(f, other) {
                const o = typeof other === 'number' || other === undefined ? null : other;
                return new Vector(...names.map((n) => f(this[n], o ? o[n] ?? 0 : other)));
            }
            add(o) { return this.map((a, b) => a + b, o); }
            subtract(o) { return this.map((a, b) => a - b, o); }
            multiply(o) { return this.map((a, b) => a * b, o); }
            divide(o) { return this.map((a, b) => a / b, o); }
            min(o) { return this.map((a, b) => Math.min(a, b), o); }
            max(o) { return this.map((a, b) => Math.max(a, b), o); }
            mix(o, t) { return this.map((a, b) => a + (b - a) * t, o); }
            abs() { return this.map(Math.abs); }
            floor() { return this.map(Math.floor); }
            ceil() { return this.map(Math.ceil); }
            round() { return this.map(Math.round); }
            negate() { return this.map((a) => -a); }
            copy() { return new Vector(this); }
            dot(o) { return names.reduce((sum, n) => sum + this[n] * (o[n] ?? 0), 0); }
            lengthSqr() { return this.dot(this); }
            length() { return Math.sqrt(this.lengthSqr()); }
            distance(o) { return this.subtract(o).length(); }
            normalize() { const l = this.length(); return l > 0 ? this.divide(l) : this.copy(); }
            reflect(n) { return this.subtract(n.multiply(2 * this.dot(n))); }
            equals(o) { return names.every((n) => this[n] === o[n]); }
            cross(o) {
                return new Vector(this.y * o.z - this.z * o.y, this.z * o.x - this.x * o.z, this.x * o.y - this.y * o.x);
            }
            perpendicular() { return new Vector(-this.y, this.x); }
            toString() { return names.map((n) => this[n]).join(' '); }
        }
        return Vector;
    };
    const Vec2 = vectorClass(['x', 'y']);
    const Vec3 = vectorClass(['x', 'y', 'z']);
    const Vec4 = vectorClass(['x', 'y', 'z', 'w']);
    Object.assign(globalThis, { Vec2, Vec3, Vec4 });

    const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
    const WEMath = {
        PI: Math.PI, pi: Math.PI, deg2rad: Math.PI / 180, rad2deg: 180 / Math.PI,
        mix: (a, b, t) => a + (b - a) * t,
        clamp,
        smoothStep: (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); },
        smoothstep: (a, b, x) => WEMath.smoothStep(a, b, x),
        fract: (x) => x - Math.floor(x),
        sign: Math.sign,
    };
    const hsv2rgb = (c) => {
        const h = ((c.x % 1) + 1) % 1, s = c.y, v = c.z;
        const k = (n) => { const m = (n + h * 6) % 6; return v - v * s * Math.max(0, Math.min(m, 4 - m, 1)); };
        return new Vec3(k(5), k(3), k(1));
    };
    const rgb2hsv = (c) => {
        const max = Math.max(c.x, c.y, c.z), min = Math.min(c.x, c.y, c.z), d = max - min;
        let h = 0;
        if (d > 0) {
            if (max === c.x) h = ((c.y - c.z) / d) % 6;
            else if (max === c.y) h = (c.z - c.x) / d + 2;
            else h = (c.x - c.y) / d + 4;
            h = ((h / 6) % 1 + 1) % 1;
        }
        return new Vec3(h, max > 0 ? d / max : 0, max);
    };
    const WEColor = { hsv2rgb, rgb2hsv, normalizeColor: (c) => new Vec3(c).divide(255), expandColor: (c) => new Vec3(c).multiply(255) };
    const WEVector = {
        Vec2, Vec3, Vec4,
        angleVector2: (angle) => new Vec2(Math.cos(angle * WEMath.deg2rad), Math.sin(angle * WEMath.deg2rad)),
        vectorAngle2: (v) => Math.atan2(v.y, v.x) * WEMath.rad2deg,
    };
    const modules = { WEMath, WEColor, WEVector };

    // The clock. `now` is pinned when the Rust side asks (to match a capture), else the real one.
    const RealDate = Date;
    let epoch = null;
    let runtime = 0;
    const now = () => (epoch === null ? RealDate.now() : epoch + runtime * 1000);
    class PinnedDate extends RealDate {
        constructor(...args) { if (args.length === 0) super(now()); else super(...args); }
        static now() { return now(); }
    }
    globalThis.Date = PinnedDate;

    // The script whose code is running: `getAnimation()` without a name means that script's own value.
    let current = null;
    const as = (script, body) => {
        const before = current;
        current = script;
        try { return body(); } finally { current = before; }
    };

    let timers = [];
    let timerId = 0;
    const schedule = (callback, ms, repeat) => {
        timerId += 1;
        const id = timerId;
        timers.push({ id, callback, owner: current, due: runtime + (ms || 0) / 1000, every: repeat ? Math.max(ms || 0, 1) / 1000 : 0 });
        // WE hands back the function that cancels it.
        return () => { timers = timers.filter((t) => t.id !== id); };
    };
    const cancel = (stop) => { if (typeof stop === 'function') stop(); };

    const audioBuffers = [];
    const audio = (resolution) => {
        // Three sizes there are, and whatever else a script asks for it gets the first with room for.
        const n = [16, 32, 64].find((size) => size >= (Number(resolution) || 16)) || 64;
        const side = () => new Float32Array(n);
        const buffers = { left: side(), right: side(), average: side(), resolution: n };
        audioBuffers.push(buffers);
        return buffers;
    };

    const engine = {
        frametime: 0, runtime: 0, timeOfDay: 0,
        canvasSize: new Vec2(1920, 1080), screenResolution: new Vec2(1920, 1080),
        userProperties: {},
        AUDIO_RESOLUTION_16: 16, AUDIO_RESOLUTION_32: 32, AUDIO_RESOLUTION_64: 64,
        registerAudioBuffers: audio,
        registerAsset: (file) => file,
        setTimeout: (f, ms) => schedule(f, ms, false), setInterval: (f, ms) => schedule(f, ms, true),
        clearTimeout: cancel, clearInterval: cancel,
        isDesktopDevice: () => true, isMobileDevice: () => false, isWallpaper: () => true, isScreensaver: () => false,
        isRunningInEditor: () => false, isPortrait: () => false, isLandscape: () => true,
        openUserShortcut: () => {},
    };
    const input = { cursorWorldPosition: new Vec3(960, 540, 0), cursorScreenPosition: new Vec2(960, 540), cursorLeftDown: false };
    const messages = [];
    const note = (...args) => { if (messages.length < 50) messages.push(args.map(String).join(' ')); };
    const storage = new Map();

    // One timeline and where it is: a keyframe track, a puppet clip on a layer, or a sprite sheet. The Rust side
    // draws whatever frame it reports. `position` runs over a period of two lengths for a mirrored one.
    class Playback {
        #position = 0;
        #playing;
        #length;
        #mode;
        #events;
        constructor({ name = '', fps = 30, length = 0, mode = 'loop', paused = false, events = [], rate = 1 }) {
            this.name = name;
            this.rate = rate;
            this.#length = length;
            this.#mode = mode;
            this.#events = events;
            this.#playing = !paused;
            Object.defineProperties(this, { fps: { value: fps, enumerable: true }, frameCount: { value: length, enumerable: true } });
        }
        get duration() { return this.fps > 0 ? this.frameCount / this.fps : 0; }
        get #period() { return this.#mode === 'mirror' ? this.#length * 2 : this.#length; }
        play() {
            // One that ran to its end starts over; a paused one goes on.
            if (!this.#playing && this.#mode === 'single' && this.#position === (this.rate < 0 ? 0 : this.#length)) {
                this.#position = this.rate < 0 ? this.#length : 0;
            }
            this.#playing = true;
        }
        pause() { this.#playing = false; }
        stop() { this.#playing = false; this.#position = 0; }
        isPlaying() { return this.#playing; }
        getFrame() { return this.#position > this.#length ? this.#period - this.#position : this.#position; }
        setFrame(frame) {
            const wanted = Number(frame) || 0, period = this.#period;
            if (this.#mode === 'single' || period <= 0) this.#position = clamp(wanted, 0, this.#length);
            else this.#position = ((wanted % period) + period) % period;
        }
        // Move on by `dt` seconds. Returns the events passed, in order, and whether an end was.
        _advance(dt) {
            const from = this.#position, period = this.#period, single = this.#mode === 'single';
            const step = dt * this.fps * (Number(this.rate) || 0);
            if (!this.#playing || step === 0 || period <= 0) return { events: [], ended: false };
            let to = from + step;
            if (single) to = clamp(to, 0, this.#length);
            // How far along the step `frame` is met, or null: `from` itself was met by the step before.
            const met = (frame) => {
                const ahead = step > 0 ? frame - from : from - frame;
                const distance = single ? ahead : ahead - period * Math.floor(ahead / period) || period;
                return distance > 0 && distance <= Math.abs(to - from) + 1e-9 ? distance : null;
            };
            const events = [];
            for (const event of this.#events) {
                const spots = this.#mode === 'mirror' ? [event.frame, period - event.frame] : [event.frame];
                for (const spot of new Set(spots)) {
                    const distance = met(spot);
                    if (distance !== null) events.push({ distance, event });
                }
            }
            events.sort((a, b) => a.distance - b.distance);
            let ended = met(step > 0 ? this.#length : 0) !== null;
            if (single) {
                this.#position = to;
                if (to === (step > 0 ? this.#length : 0)) { this.#playing = false; ended = true; }
            } else {
                this.#position = ((to % period) + period) % period;
            }
            return { events: events.map((e) => e.event), ended };
        }
    }

    // An animated texture's, which counts whole frames.
    class TextureAnimation extends Playback {
        constructor({ frames, seconds }) { super({ fps: seconds > 0 ? frames / seconds : 0, length: frames }); }
        getFrame() { return Math.floor(super.getFrame()) % this.frameCount; }
        // Back onto the clock every layer with this texture shares.
        join() {
            this.rate = 1;
            this.setFrame(runtime * this.fps);
            this.play();
        }
    }

    // A puppet clip playing on a layer.
    class AnimationLayer extends Playback {
        #ended = [];
        #age = 0;
        #layer;
        constructor(layer, clip, options) {
            super({ ...clip, length: clip.frameCount, name: options.name || clip.name, rate: options.rate ?? 1 });
            this.#layer = layer;
            this._clip = clip.id;
            this._once = !!options.once;
            for (const [field, value] of Object.entries({
                visible: true, blend: 1, additive: false, blendin: false, blendout: false, blendtime: 0.5,
            })) this[field] = options[field] ?? value;
        }
        getAnimation(name) { return findAnimation(this.#layer, name); }
        addEndedCallback(callback) { this.#ended.push({ callback, owner: current }); }
        _advance(dt) {
            if (this.isPlaying()) this.#age += dt;
            const passed = super._advance(dt);
            if (passed.ended) {
                for (const { callback, owner } of this.#ended.slice()) {
                    try { as(owner, () => callback(this)); } catch (error) { note('ended callback:', error); }
                }
            }
            return passed;
        }
        _pose() {
            let blend = Number(this.blend) || 0;
            if (this.blendin && this.blendtime > 0) blend *= Math.min(1, this.#age / this.blendtime);
            if (this.blendout && this.blendtime > 0 && this.fps > 0) {
                const left = (this.rate < 0 ? this.getFrame() : this.frameCount - this.getFrame()) / (this.fps * Math.max(Math.abs(this.rate), 1e-3));
                blend *= Math.min(1, left / this.blendtime);
            }
            return this.visible && blend !== 0 ? { id: this._clip, frame: this.getFrame(), blend, additive: !!this.additive } : null;
        }
        // State machines are a feature of 3D models.
        requestTarget() { return false; }
        getTarget() { return ''; }
        getState() { return ''; }
        getAvailableTargetRequests() { return []; }
        setBlendParameter() { return false; }
        resetBlendParameter() { return false; }
        resetBlendParameters() { return false; }
    }

    class AnimationEvent {
        constructor({ name, frame }) { this.name = name; this.frame = frame; }
    }
    AnimationEvent.LIFECYCLE_ENTER = 'enter';
    AnimationEvent.LIFECYCLE_EXIT = 'exit';

    // The timeline an animated value plays on, by its animation's name, its path or its last key; without a name,
    // the running script's own value. One that belongs to a sibling's group plays on the sibling's.
    const findAnimation = (layer, name) => {
        const path = name ?? (current && current.layer === layer ? current.path : null);
        const track = path === null ? null
            : layer._tracks.find((t) => t.path === path) || layer._tracks.find((t) => t.name === path)
                || layer._tracks.find((t) => t.path.split('.').pop() === path);
        return track ? track.playback : null;
    };

    // `"1 0.5"` as the vector it is; anything else as it came.
    const published = (value) => {
        if (typeof value !== 'string') return value;
        const parts = value.trim().split(/\s+/).map(Number);
        const kind = [Vec2, Vec3, Vec4][parts.length - 2];
        return kind && parts.every(Number.isFinite) ? new kind(...parts) : value;
    };

    // What a script on an effect's uniform is bound to: `thisObject.scale` there is the shader's, not the layer's.
    // 3497488774's grass and ground vanished when it was the layer's.
    class Material {
        #layer;
        constructor(layer, values) {
            this.#layer = layer;
            for (const [key, value] of Object.entries(values)) this[key] = published(value);
        }
        getAnimation(name) { return findAnimation(this.#layer, name); }
        setValue(key, value) { this[key] = value; }
        getValue(key) { return this[key]; }
    }
    class Effect {
        #layer;
        #materials;
        constructor(layer, { name, visible, passes }) {
            this.#layer = layer;
            this.name = name;
            this.visible = visible;
            this.#materials = passes.map((values) => new Material(layer, values));
        }
        getAnimation(name) { return findAnimation(this.#layer, name); }
        getMaterial(index) { return this.#materials[Number(index) || 0] || null; }
        getMaterialCount() { return this.#materials.length; }
        setMaterialProperty(key, value) {
            for (const material of this.#materials) if (key in material) material[key] = value;
        }
        executeMaterialFunction() {}
    }

    const vectorFields = ['origin', 'scale', 'angles', 'color', 'size'];

    const layers = [];
    const byId = new Map();
    // An image layer's video texture, whether or not it holds a video: 3326873240's day/night script calls
    // `getVideoTexture().pause()` on every layer it hides, and with null it threw before showing any. Where it has got
    // to is what plays: 3448877775's curtain flutters at a `rate` of 2.
    class VideoTexture {
        #playing = true;
        #seconds;
        constructor() { this.#seconds = runtime; this.rate = 1; this.duration = 0; }
        play() { this.#playing = true; }
        pause() { this.#playing = false; }
        stop() { this.#playing = false; this.#seconds = 0; }
        isPlaying() { return this.#playing; }
        getCurrentTime() { return this.#seconds; }
        setCurrentTime(seconds) { this.#seconds = Math.max(0, Number(seconds) || 0); }
        _advance(dt) { if (this.#playing) this.#seconds += dt * (Number(this.rate) || 0); }
    }
    class Layer {
        constructor({ made, published: initial, imageLayer, particles, sounds, effects, clips, animationLayers, tracks, sheet, ...state }) {
            const hidden = (name, value) => Object.defineProperty(this, name, { value, enumerable: false, writable: true });
            hidden('_made', made ?? null);
            // Not in the scene: one a script is yet to make, or has destroyed.
            hidden('_gone', this._made !== null);
            hidden('_initial', initial ?? null);
            for (const name of ['_kind', '_config', '_by']) hidden(name, undefined);
            hidden('imageLayer', imageLayer);
            hidden('_particles', particles);
            hidden('_stopped', false);
            // What a script had it emit: when, how many there had been before, and how many.
            hidden('_released', []);
            // Whether a sound layer plays (0), waits (1) or has stopped (2), and how often it was started.
            hidden('_sounds', sounds ?? null);
            hidden('_starts', 0);
            hidden('_video', null);
            hidden('_effects', effects.map((effect) => new Effect(this, effect)));
            hidden('_clips', clips);
            hidden('_animationLayers', animationLayers.flatMap((options) => {
                const clip = clips.find((c) => c.id === options.animation) || clips[0];
                return clip ? [new AnimationLayer(this, clip, options)] : [];
            }));
            hidden('_tracks', tracks.map((track) => ({ ...track, playback: new Playback(track) })));
            for (const track of this._tracks) {
                const scope = track.path.slice(0, track.path.lastIndexOf('.') + 1);
                const owner = track.parent && this._tracks.find((t) => t.path === scope + track.parent);
                if (owner) track.playback = owner.playback;
            }
            hidden('_sheet', sheet ? new TextureAnimation(sheet) : null);
            hidden('_holders', new Map());
            Object.assign(this, state);
            // Recorded: WE hands out a copy and keeps a copy, so 2258972713 moves one vector along to place 64 bars.
            for (const field of vectorFields) {
                let held = new Vec3(state[field]);
                Object.defineProperty(this, field, { enumerable: true, get: () => copy(held), set: (value) => { held = copy(value); } });
            }
            this.parallaxDepth = new Vec2(...state.parallaxDepth);
        }
        getParent() { return this.parentId === null ? null : byId.get(this.parentId) || null; }
        setParent(layer) { this.parentId = layer ? layer.id : null; }
        getChildren() { return layers.filter((l) => l.parentId === this.id && !l._gone); }
        getTextureAnimation() { return this._sheet; }
        getAnimation(name) { return findAnimation(this, name); }
        getAnimationLayer(key) {
            const all = this._animationLayers;
            return (typeof key === 'number' ? all[key] : all.find((l) => l.name === key) || all[key]) || null;
        }
        getAnimationLayerCount() { return this._animationLayers.length; }
        createAnimationLayer(animation, config) {
            const wanted = typeof animation === 'object' && animation !== null ? animation : { animation };
            const name = wanted.animation ?? wanted.name;
            const clip = this._clips.find((c) => c.name === name || c.id === name);
            if (!clip) return null;
            const layer = new AnimationLayer(this, clip, { ...wanted, ...config });
            this._animationLayers.push(layer);
            return layer;
        }
        playSingleAnimation(animation, config) {
            return this.createAnimationLayer(animation, { ...config, once: true });
        }
        destroyAnimationLayer(key) {
            const at = this._animationLayers.indexOf(key instanceof AnimationLayer ? key : this.getAnimationLayer(key));
            if (at >= 0) this._animationLayers.splice(at, 1);
            return at >= 0;
        }
        getEffect(key) { return (typeof key === 'number' ? this._effects[key] : this._effects.find((e) => e.name === key)) || null; }
        getMaterial() { return new Material(this, {}); }
        // A particle system's or a sound layer's. A stopped system is not drawn: 3448877775's `zzz` over the pointer goes
        // while the mouse moves.
        play() {
            this._stopped = false;
            if (this._sounds === 2) this._starts += 1;
            if (this._sounds !== null) this._sounds = 0;
        }
        stop() {
            this._stopped = true;
            if (this._sounds !== null) this._sounds = 2;
        }
        emitParticles(count) {
            // Recorded: one for anything but a whole number.
            const many = Math.max(0, Math.min(Number.isInteger(count) ? count : 1, 10000));
            if (!this._particles || !many) return;
            const last = this._released.at(-1);
            this._released.push([runtime, last ? last[1] + last[2] : 0, many]);
            if (this._released.length > 64) this._released.shift();
        }
        pause() { if (this._sounds === 0) this._sounds = 1; }
        isPlaying() { return this._sounds !== null ? this._sounds === 0 : !!this._particles && !this._stopped; }
        getEffectCount() { return this._effects.length; }
        getParticleSystem() { return null; }
        getVideoTexture() { return this.imageLayer ? (this._video ??= new VideoTexture()) : null; }
        // From its own units to the scene's, a column after the other: 3450697231's clock asks `m[13]` which half it is in.
        getTransformMatrix() {
            const [x, y, z] = this.angles.toArray().map((a) => a * Math.PI / 180);
            const [sx, cx, sy, cy, sz, cz] = [Math.sin(x), Math.cos(x), Math.sin(y), Math.cos(y), Math.sin(z), Math.cos(z)];
            const [scale, at] = [this.scale.toArray(), this.origin.toArray()];
            // Turned about x, then y, then z.
            const columns = [
                [cz * cy, sz * cy, -sy], [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx],
                [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx],
            ].map((column, axis) => column.map((v) => v * scale[axis]));
            const own = [...columns.flatMap((column) => [...column, 0]), ...at, 1];
            const parent = this.getParent();
            if (!parent) return { m: own };
            const { m } = parent.getTransformMatrix();
            return { m: own.map((_, i) => [0, 1, 2, 3].reduce((sum, k) => sum + m[k * 4 + (i % 4)] * own[(i & ~3) + k], 0)) };
        }
    }
    const structured = (value) => JSON.parse(JSON.stringify(value));
    let publishedBloom = [];
    // Layers a script makes. All of them were found in a rehearsal and are among `layers`, unmade (`scene::made`).
    let rehearsal = false;
    let originals = [];
    const plain = (v) => (isVector(v) ? v.toArray().join(' ') : Array.isArray(v) ? v.map(plain)
        : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)])) : v);
    const still = (v) => (v && typeof v === 'object' && 'value' in v ? v.value : v);
    const vector = (v, usual) => new Vec3(published(plain(still(v))) ?? usual);
    const fresh = (config) => {
        const count = layers.filter((l) => l._made !== null).length;
        if (!rehearsal || count >= 2000) return null;
        const layer = new Layer({
            made: count, id: -1 - count, name: config.name ?? '', parentId: config.parent ?? null,
            origin: [0, 0, 0], scale: [1, 1, 1], angles: [0, 0, 0], color: [1, 1, 1], size: vector(config.size, 0).toArray(),
            visible: true, alpha: 1, brightness: 1, text: still(config.text) ?? null, horizontalalign: config.horizontalalign, verticalalign: config.verticalalign, parallaxDepth: [1, 1], alignment: config.alignment,
            imageLayer: !!config.image, particles: !!config.particle, clips: [], animationLayers: [], tracks: [],
            effects: (config.effects ?? []).map((effect) => ({
                name: effect.name, visible: true, passes: (effect.passes ?? []).map((pass) => pass.constantshadervalues ?? {}),
            })),
        });
        layer._config = config;
        layer._by = current ? current.layer : null;
        layers.push(layer);
        byId.set(layer.id, layer);
        return layer;
    };
    const createLayer = (wanted) => {
        const config = typeof wanted === 'string' ? { image: wanted } : plain(wanted);
        if (!config) return null;
        const kind = `${config.image}|${config.particle}|${still(config.text)}`;
        const free = layers.filter((l) => l._made !== null && l._gone).sort((a, b) => a._made - b._made);
        const layer = free.find((l) => l._kind === kind) ?? free.find((l) => l._kind === undefined) ?? fresh(config);
        if (!layer) return null;
        layer._kind = kind;
        layer._gone = false;
        layer.visible = still(config.visible) ?? true;
        layer.alpha = still(config.alpha) ?? 1;
        layer.origin = vector(config.origin, 0);
        layer.scale = vector(config.scale, 1);
        layer.color = vector(config.color, 1);
        layer.angles = vector(config.angles, 0).multiply(180 / Math.PI);
        return layer;
    };
    const present = () => layers.filter((l) => !l._gone);
    const layerOf = (key) => (key instanceof Layer ? key : thisScene.getLayer(key));
    const thisScene = {
        getLayer: (key) => (typeof key === 'number' ? byId.get(key) : (layers.find((l) => l.name === key && l._made === null) || present().find((l) => l.name === key))) || null,
        getLayerByID: (id) => byId.get(Number(id)) || null,
        getLayerCount: () => present().length,
        getAnimation: (name) => layers.reduce((found, layer) => found || findAnimation(layer, name), null),
        getLayerIndex: (layer) => layers.indexOf(layer),
        enumerateLayers: present,
        getInitialLayerConfig: (key) => structured(layerOf(key)?._initial ?? null),
        createLayer,
        destroyLayer(key) { const layer = layerOf(key); if (layer) layer._gone = true; return !!layer; },
        // The rehearsal has put the new layers where they belong; the scene's own stay where they are.
        sortLayer(key, index) {
            const layer = layerOf(key);
            if (!rehearsal || !layer || layer._made === null) return;
            layers.splice(layers.indexOf(layer), 1);
            layers.splice(Math.max(0, Math.min(Number(index) || 0, layers.length)), 0, layer);
        },
        bloom: false, bloomstrength: 1, bloomthreshold: 1,
    };

    // Whoever is running, not whoever wrote the code: 3497488774 keeps its sway helper in one layer's script and
    // calls it through `shared` from 52 others, each expecting its own layer.
    Object.defineProperties(globalThis, {
        thisLayer: { get: () => current && current.layer },
        thisObject: { get: () => current && current.holder },
    });
    Object.assign(globalThis, {
        engine, input, shared: {}, thisScene, WEMath, WEColor, WEVector,
        console: { log: note, warn: note, error: note, info: note, debug: note },
        localStorage: {
            get: (k) => storage.get(k), set: (k, v) => { storage.set(k, v); }, delete: (k) => { storage.delete(k); },
            clear: () => storage.clear(), LOCATION_GLOBAL: 0, LOCATION_SCREEN: 1,
        },
        setTimeout: engine.setTimeout, setInterval: engine.setInterval,
        clearTimeout: cancel, clearInterval: cancel,
        AnimationEvent,
        MediaPlaybackEvent: { PLAYBACK_STOPPED: 0, PLAYBACK_PLAYING: 1, PLAYBACK_PAUSED: 2 },
        createScriptProperties: () => {
            const values = {};
            const builder = {};
            const colors = [];
            const add = (spec) => {
                if (!spec || spec.name === undefined) return builder;
                const first = spec.options && spec.options[0];
                values[spec.name] = spec.value === undefined && first ? first.value : spec.value;
                return builder;
            };
            ['addCheckbox', 'addText', 'addTextArea', 'addSlider', 'addColor', 'addCombo', 'addSpinner',
                'addFilePicker', 'addDirectoryPicker', 'addLabel', 'addTextInput']
                .forEach((name) => { builder[name] = add; });
            builder.addColor = (spec) => { if (spec) colors.push(spec.name); return add(spec); };
            // The published values are in place as soon as the builder finishes: 3497488774's clock reads its
            // language while its module is still loading. A colour is a Vec3, as its scripts multiply it.
            builder.finish = () => {
                Object.assign(values, publishedProperties);
                for (const name of colors) if (values[name] !== undefined) values[name] = new Vec3(values[name]);
                return values;
            };
            return builder;
        },
    });

    // A property's value in the shape the layer keeps it: a number spreads over a vector.
    const coerce = (field, value) => {
        if (vectorFields.includes(field)) return new Vec3(value);
        if (field === 'parallaxDepth') return new Vec2(value);
        if (field === 'visible') return !!value;
        if (field === 'alpha') return Number(value);
        return value;
    };
    const layerFields = new Set([...vectorFields, 'visible', 'alpha', 'text', 'parallaxDepth', 'brightness']);

    const scripts = [];
    // The `scriptproperties` the scene saved for the script being loaded.
    let publishedProperties = null;
    const fail = (script, stage, error) => {
        script.failed = `${stage}: ${error && error.message ? error.message : error}`;
    };
    const isVector = (value) => value instanceof Vec2 || value instanceof Vec3 || value instanceof Vec4;
    const copy = (value) => (isVector(value) ? value.copy() : value);
    // A copy, as WE hands it: 3219908811 keeps `init`'s value as its baseline and mutates `update`'s.
    const get = (script) => copy(script.holder[script.key]);
    const set = (script, value) => {
        if (value === undefined) return;
        const spread = isVector(script.published) && !isVector(value);
        script.holder[script.key] = script.field ? coerce(script.field, value) : spread ? new script.published.constructor(value) : value;
    };
    const call = (script, stage, name, ...args) => {
        const entry = !script.failed && script.module && script.module[name];
        if (typeof entry !== 'function') return;
        try {
            const result = as(script, () => entry(...args));
            if (name !== 'applyUserProperties') set(script, result);
        } catch (error) {
            fail(script, stage, error);
        }
    };
    // The object a value sits on, which is the script's `thisObject`: the layer, or the effect, material or
    // animation layer its path leads through.
    const holderOf = (layer, path) => {
        if (layerFields.has(path) || !path.includes('.')) return layer;
        const scope = path.slice(0, path.lastIndexOf('.'));
        const [kind, index, , pass] = scope.split('.');
        const found = kind === 'effects' && layer._effects[index]
            ? (pass === undefined ? layer._effects[index] : layer._effects[index].getMaterial(pass))
            : kind === 'animationlayers' ? layer._animationLayers[index] : null;
        if (found) return found;
        if (!layer._holders.has(scope)) layer._holders.set(scope, { getAnimation: (name) => findAnimation(layer, name) });
        return layer._holders.get(scope);
    };
    // A value that has a track and a script holds what the track says until the script says otherwise.
    const applyTrack = (track) => {
        const { holder, key, published } = track.target;
        const sampled = __weSample(track.sample, track.playback.getFrame());
        const unit = key === 'angles' && holder instanceof Layer ? WEMath.rad2deg : 1;
        const at = (channel, base) => {
            const value = sampled[channel];
            return value === undefined || value === null ? base : (track.relative ? base : 0) + value * unit;
        };
        if (isVector(published)) holder[key] = new published.constructor(...published.toArray().map((base, i) => at(i, base)));
        else if (typeof published === 'number') holder[key] = at(0, published);
    };
    const advanceAnimations = (dt) => {
        for (const layer of layers) {
            const passed = [];
            if (layer._video) layer._video._advance(dt);
            for (const playback of [...new Set(layer._tracks.map((t) => t.playback)), ...layer._animationLayers, ...(layer._sheet ? [layer._sheet] : [])]) {
                passed.push(...playback._advance(dt).events);
            }
            if (layer._animationLayers.some((l) => l._once && !l.isPlaying())) {
                layer._animationLayers = layer._animationLayers.filter((l) => !l._once || l.isPlaying());
            }
            for (const track of layer._tracks) if (track.target) applyTrack(track);
            for (const event of passed) {
                for (const script of scripts) {
                    if (script.layer === layer) call(script, 'animationEvent', 'animationEvent', new AnimationEvent(event), get(script));
                }
            }
        }
    };

    let pointerMoved = false;
    // The layers the pointer is over, and those its button went down on.
    let under = new Set();
    let held = new Set();
    const pointerEvent = () => ({ worldPosition: new Vec3(input.cursorWorldPosition), screenPosition: new Vec2(input.cursorScreenPosition) });
    // Tell the scripts of layer `at` of something the pointer did there.
    const tell = (at, name) => {
        for (const script of scripts) {
            if (script.layer !== layers[at] || script.failed || !script.module || typeof script.module[name] !== 'function') continue;
            try { as(script, () => script.module[name](pointerEvent())); } catch (error) { note(`${name}:`, error); }
        }
    };
    // `RegExp.$1` to `$9`, the groups of whichever match came last: every browser engine keeps them and QuickJS does not.
    // The `Date.prototype.format` that 2932157836's clocks bring along reads them.
    const exec = RegExp.prototype.exec;
    RegExp.prototype.exec = function (text) {
        const found = exec.call(this, text);
        if (found) for (let n = 1; n < 10; n += 1) RegExp['$' + n] = found[n] ?? '';
        return found;
    };

    globalThis.__we = {
        modules,
        // The real pointer, in fractions of the canvas from its top left.
        point(x, y) {
            const { x: width, y: height } = engine.canvasSize;
            input.cursorWorldPosition = new Vec3(x * width, (1 - y) * height, 0);
            // In pixels of `engine.screenResolution`: 3509243656 halves that to find the middle.
            input.cursorScreenPosition = new Vec2(x * engine.screenResolution.x, y * engine.screenResolution.y);
            pointerMoved = true;
        },
        // The layers the pointer is over now, by index, and what its button did since the last step.
        press(over, pressed, released) {
            // A layer a script has made less than solid lets the pointer through: 3497488774's button, its panel shut.
            const now = new Set(over.filter((at) => layers[at].solid !== false));
            for (const at of now) if (!under.has(at)) tell(at, 'cursorEnter');
            for (const at of under) if (!now.has(at)) tell(at, 'cursorLeave');
            under = now;
            if (pressed) {
                input.cursorLeftDown = true;
                held = new Set(now);
                for (const at of now) tell(at, 'cursorDown');
            }
            if (released) {
                input.cursorLeftDown = false;
                // Whatever was pressed hears of the release, wherever the pointer went meanwhile.
                for (const at of new Set([...held, ...now])) tell(at, 'cursorUp');
                for (const at of now) if (held.has(at)) tell(at, 'cursorClick');
                held = new Set();
            }
        },
        // Something about what the media player plays, for every script that listens. A colour comes as an array.
        media(name, event) {
            for (const script of scripts) {
                const heard = !script.failed && script.module && script.module[name];
                if (typeof heard !== 'function') continue;
                const own = Object.fromEntries(Object.entries(event).map(([key, v]) => [key, Array.isArray(v) ? new Vec3(v) : v]));
                try { as(script, () => heard(own)); } catch (error) { note(`${name}:`, error); }
            }
        },
        configure(config) {
            engine.canvasSize = new Vec2(config.canvas[0], config.canvas[1]);
            engine.screenResolution = new Vec2(config.canvas[0], config.canvas[1]);
            input.cursorWorldPosition = new Vec3(config.canvas[0] / 2, config.canvas[1] / 2, 0);
            input.cursorScreenPosition = new Vec2(config.canvas[0] / 2, config.canvas[1] / 2);
            engine.userProperties = config.userProperties;
            for (const name of config.colors) engine.userProperties[name] = new Vec3(engine.userProperties[name]);
            epoch = config.epoch;
            // With the clock pinned, chance is too: 3509243656 throws its suns somewhere new every time.
            if (epoch !== null) {
                let roll = 1;
                Math.random = () => { roll = (roll * 48271) % 2147483647; return roll / 2147483647; };
            }
            [thisScene.bloom, thisScene.bloomstrength, thisScene.bloomthreshold] = publishedBloom = config.bloom;
            rehearsal = config.rehearsal;
            for (const state of config.layers) {
                const layer = new Layer(state);
                layers.push(layer);
                byId.set(layer.id, layer);
            }
            originals = layers.slice();
        },
        register(index, path, factory, properties, initial) {
            const layer = layers[index];
            const field = layerFields.has(path) ? path : null;
            const holder = holderOf(layer, path);
            const key = path.split('.').pop();
            if (holder[key] === undefined) holder[key] = published(initial);
            const script = { layer, path, field, holder, key, published: copy(holder[key]), module: null, failed: null };
            scripts.push(script);
            const track = layer._tracks.find((t) => t.path === path);
            if (track) track.target = script;
            try {
                publishedProperties = properties;
                script.module = as(script, factory);
            } catch (error) {
                fail(script, 'loading', error);
            }
        },
        made: () => layers.filter((l) => l._made !== null).length,
        rehearsed() {
            return JSON.stringify(layers.map((l) => {
                const made = l._made !== null;
                return { index: made ? null : originals.indexOf(l), made: l._made, config: made ? l._config : null, by: made && l._by !== null ? originals.indexOf(l._by) : null, alignment: l.alignment ?? null };
            }));
        },
        // A script QuickJS interrupts cannot catch that itself, so the pass keeps a cursor: `run` goes on from
        // the script after the one being called, and `interrupted` marks that one failed.
        cursor: 0,
        stage: 'init',
        run() {
            while (this.cursor < scripts.length) {
                const script = scripts[this.cursor];
                this.cursor += 1;
                if (this.stage === 'init') call(script, 'init', 'init', get(script));
                // After every init, not after each: 3497488774's layers apply their settings through
                // helpers a later layer's init has not finished preparing yet.
                else if (this.stage === 'apply') call(script, 'apply', 'applyUserProperties', engine.userProperties);
                else call(script, 'update', 'update', get(script));
            }
        },
        listen(left, right) {
            for (const buffers of audioBuffers) {
                const each = left.length / buffers.resolution;
                for (let band = 0; band < buffers.resolution; band += 1) {
                    const loudest = (side) => Math.max(...side.slice(band * each, (band + 1) * each));
                    buffers.left[band] = loudest(left);
                    buffers.right[band] = loudest(right);
                    buffers.average[band] = (buffers.left[band] + buffers.right[band]) / 2;
                }
            }
        },
        interrupted() {
            if (this.cursor > 0) fail(scripts[this.cursor - 1], this.stage, 'interrupted: ran past its budget');
        },
        dropTimers() { timers = []; },
        begin_stage(stage) { this.stage = stage; this.cursor = 0; },
        begin(time, dt) {
            runtime = time;
            engine.runtime = time;
            engine.frametime = dt;
            const d = new PinnedDate();
            engine.timeOfDay = (d.getHours() * 3600 + d.getMinutes() * 60 + d.getSeconds()) / 86400;
            current = null;
            advanceAnimations(dt);
            const due = timers.filter((t) => t.due <= time);
            timers = timers.filter((t) => t.due > time || t.every > 0);
            for (const timer of due) {
                while (timer.every > 0 && timer.due <= time) timer.due += timer.every;
                try { as(timer.owner, timer.callback); } catch (error) { note('timer:', error); }
            }
            if (pointerMoved) {
                pointerMoved = false;
                for (const script of scripts) {
                    const moved = !script.failed && script.module && script.module.cursorMove;
                    if (typeof moved !== 'function') continue;
                    try { as(script, () => moved(pointerEvent())); } catch (error) { note('cursorMove:', error); }
                }
            }
            this.cursor = 0;
            this.stage = 'update';
        },
        state() {
            const bloom = [thisScene.bloom, thisScene.bloomstrength, thisScene.bloomthreshold];
            // Whatever a script left in a vector field, a vector comes out.
            const vector = (v) => new Vec3(v ?? 0).toArray().map((c) => Number(c) || 0);
            const depth = (v) => [Number(v && v.x) || 0, Number(v && v.y) || 0];
            return JSON.stringify({
                layers: layers.map((l) => ({
                    depth: depth(l.parallaxDepth),
                    visible: !!l.visible && !l._gone && !(l._particles && l._stopped), alpha: Number(l.alpha), origin: vector(l.origin), scale: vector(l.scale),
                    angles: vector(l.angles), color: vector(l.color), text: typeof l.text === 'string' ? l.text : null,
                    align: typeof l.text === 'string' ? [String(l.horizontalalign), String(l.verticalalign)] : null,
                    clips: l._animationLayers.map((a) => a._pose()).filter((pose) => pose),
                    tracks: l._tracks.map((t) => t.playback.getFrame()),
                    sheet: l._sheet ? l._sheet.getFrame() : null,
                    video: l._video ? l._video.getCurrentTime() : null,
                    released: l._released,
                    sound: l._sounds !== null ? [l._sounds, l._starts, Number(l.volume) || 0] : null,
                })),
                values: scripts.map((s) => (s.field ? null : s.holder[s.key] ?? null)),
                failures: scripts.map((s) => s.failed),
                messages,
                bloom: bloom.some((value, i) => value !== publishedBloom[i])
                    ? { on: !!bloom[0], strength: Number(bloom[1]) || 0, threshold: Number(bloom[2]) || 0 } : null,
            });
        },
    };
})();
