// What Wallpaper Engine gives a web wallpaper's page, put there before any script of its own runs.
// `HOST` is { properties, folders, picked, fps, volume }, written in front of this by `web::script`.
(() => {
    if (window !== window.top || !window.chrome?.webview) return;
    const { properties, folders, picked, fps, volume } = HOST;
    const native = window.chrome.webview;
    const tell = (said) => native.postMessage(JSON.stringify(said));

    // What goes wrong in the page is for whoever started us to see.
    const report = (text) => tell({ log: String(text).slice(0, 300) });
    addEventListener("error", (event) => {
        const from = event.target;
        if (from && from !== window) report(`not loaded: ${from.currentSrc || from.src || from.href || from.tagName}`);
        else report(`${event.message} (${event.filename}:${event.lineno})`);
    }, true);
    addEventListener("unhandledrejection", (event) => report(`unhandled: ${event.reason}`));

    const call = (listener, ...given) => {
        try {
            listener(...given);
        } catch (error) {
            report(error?.stack ?? error);
        }
    };

    // Files the user picked are at an address of their own, and pages look for them at `file:///` and what the setting says.
    const real = (text) => typeof text === "string" ? text.replace(/file:\/{2,3}picked\//g, () => picked) : text;
    for (const [type, own] of [[HTMLImageElement, true], [HTMLMediaElement, true], [HTMLSourceElement, false]]) {
        const src = Object.getOwnPropertyDescriptor(type.prototype, "src");
        Object.defineProperty(type.prototype, "src", { ...src, set(value) {
            const there = real(value);
            // Or a canvas it is drawn on could not be read, as it can in WE.
            if (own && there !== value) this.crossOrigin = "anonymous";
            src.set.call(this, there);
        } });
    }
    const ask = window.fetch, open = XMLHttpRequest.prototype.open;
    window.fetch = (what, ...rest) => ask.call(window, real(what), ...rest);
    XMLHttpRequest.prototype.open = function (method, url, ...rest) {
        return open.call(this, method, real(String(url)), ...rest);
    };
    // The rest is styles and markup, which can be put right a moment later.
    const mend = (element) => {
        for (const name of ["style", "src", "href", "poster"]) {
            const value = element.getAttribute?.(name);
            if (value?.includes("file://") && real(value) !== value) element.setAttribute(name, real(value));
        }
        if (element.localName === "style" && real(element.textContent) !== element.textContent) element.textContent = real(element.textContent);
    };
    new MutationObserver((changes) => {
        for (const { target, addedNodes } of changes) {
            mend(target);
            for (const node of addedNodes) if (node.nodeType === 1) [node, ...node.querySelectorAll("[style], [src], [href], [poster], style")].forEach(mend);
        }
    }).observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ["style", "src", "href", "poster"] });

    // The settings come right after `load`, and then those that change. A listener set later hears nothing of the first (recorded).
    let told = false;
    const listing = (name, before, now) => {
        const listener = window.wallpaperPropertyListener;
        const added = now.filter((file) => !before.includes(file)), removed = before.filter((file) => !now.includes(file));
        if (removed.length && listener?.userDirectoryFilesRemoved) call(() => listener.userDirectoryFilesRemoved(name, removed));
        if (added.length && listener?.userDirectoryFilesAddedOrChanged) call(() => listener.userDirectoryFilesAddedOrChanged(name, added));
    };
    const whole = (name) => properties[name]?.mode === "fetchall";
    addEventListener("load", () => setTimeout(() => {
        told = true;
        const listener = window.wallpaperPropertyListener;
        if (listener?.applyUserProperties) call((given) => listener.applyUserProperties(given), properties);
        if (listener?.applyGeneralProperties) call((given) => listener.applyGeneralProperties(given), { fps });
        for (const [name, files] of Object.entries(folders)) if (whole(name)) listing(name, [], files);
    }));
    const choose = (changed, now) => {
        const before = { ...folders };
        Object.assign(properties, changed);
        for (const name of Object.keys(folders)) delete folders[name];
        Object.assign(folders, now);
        if (!told) return;
        const listener = window.wallpaperPropertyListener;
        if (listener?.applyUserProperties) call((given) => listener.applyUserProperties(given), changed);
        for (const name of new Set([...Object.keys(before), ...Object.keys(folders)])) if (whole(name)) listing(name, before[name] ?? [], folders[name] ?? []);
    };

    // Both sides' 64 bands, left first, thirty times a second.
    let hears = null;
    window.wallpaperRegisterAudioListener = (listener) => {
        hears = listener;
        tell({ wants: "audio" });
    };

    // One listener for each kind of news; a new one of any kind is told everything again, and so are the others (recorded).
    const listeners = {}, latest = {};
    const spread = () => {
        for (const [kind, event] of Object.entries(latest)) if (listeners[kind]) call(listeners[kind], event);
    };
    for (const kind of ["Status", "Playback", "Properties", "Thumbnail", "Timeline"]) {
        window[`wallpaperRegisterMedia${kind}Listener`] = (listener) => {
            listeners[kind] = listener;
            tell({ wants: "media" });
            setTimeout(spread);
        };
    }
    window.wallpaperMediaIntegration = { PLAYBACK_STOPPED: 0, PLAYBACK_PLAYING: 1, PLAYBACK_PAUSED: 2 };

    // One of the files of the folder that was picked, or "" at once when none was (recorded).
    window.wallpaperRequestRandomFileForProperty = (name, answer) => {
        const files = folders[name] ?? [];
        answer?.(name, files[Math.floor(Math.random() * files.length)] ?? "");
    };
    window.wallpaperGetUtilities = () => ({ isWallpaper: () => true, isScreensaver: () => false });

    // What plays stands still while the wallpaper is paused, and goes on where it was. An element need not be in the document.
    const played = new Set(), start = HTMLMediaElement.prototype.play;
    let held = [];
    HTMLMediaElement.prototype.play = function () {
        if (!this.isConnected) played.add(new WeakRef(this));
        return start.call(this);
    };
    const hold = (paused) => {
        const loose = [...played].map((element) => element.deref()).filter(Boolean);
        const playing = paused ? [...document.querySelectorAll("audio, video"), ...loose].filter((element) => !element.paused) : [];
        for (const element of playing) element.pause();
        for (const element of held.splice(0)) element.play().catch(() => {});
        held = [...new Set(playing)];
    };

    native.addEventListener("message", ({ data }) => {
        if (data.user) choose(data.user, data.folders);
        if (data.audio && hears) call(hears, data.audio);
        if (data.media) {
            latest[data.media] = data.event;
            if (listeners[data.media]) call(listeners[data.media], data.event);
        }
        if ("paused" in data) {
            const listener = window.wallpaperPropertyListener;
            if (listener?.setPaused) call((paused) => listener.setPaused(paused), data.paused);
            hold(data.paused);
        }
    });

    // The volume, beneath the page's own. Silence is the browser's business (`IsMuted`).
    if (volume <= 0 || volume >= 1) return;
    const media = HTMLMediaElement.prototype;
    const own = Object.getOwnPropertyDescriptor(media, "volume");
    const wanted = new WeakMap(), routed = new WeakSet();
    const apply = (element) => own.set.call(element, (wanted.get(element) ?? 1) * (routed.has(element) ? 1 : volume));
    Object.defineProperty(media, "volume", {
        configurable: true,
        enumerable: true,
        get() {
            return wanted.get(this) ?? 1;
        },
        set(value) {
            own.set.call(this, value); // throws for what is no volume
            wanted.set(this, Number(value));
            apply(this);
        },
    });
    const play = media.play;
    media.play = function () {
        apply(this);
        return play.call(this);
    };
    document.addEventListener("play", (event) => event.target instanceof HTMLMediaElement && apply(event.target), true);

    // An element taken into a graph is turned down where the graph ends, and not twice.
    const take = AudioContext.prototype.createMediaElementSource;
    AudioContext.prototype.createMediaElementSource = function (element) {
        const source = take.call(this, element);
        routed.add(element);
        apply(element);
        return source;
    };
    const ends = new WeakMap(), connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function (to, ...ports) {
        if (!(to instanceof AudioDestinationNode) || !(to.context instanceof AudioContext)) return connect.call(this, to, ...ports);
        let end = ends.get(to);
        if (!end) {
            end = to.context.createGain();
            end.gain.value = volume;
            ends.set(to, end);
            connect.call(end, to);
        }
        connect.call(this, end, ...ports.slice(0, 1));
        return to;
    };
    const part = AudioNode.prototype.disconnect;
    AudioNode.prototype.disconnect = function (from, ...ports) {
        return part.call(this, ...(from === undefined ? [] : [ends.get(from) ?? from, ...ports]));
    };
})();
