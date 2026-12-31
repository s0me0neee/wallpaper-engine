// What Wallpaper Engine gives a web wallpaper's page, put there before any script of its own runs.
// `HOST` is { properties, fps, volume }, written in front of this by `web::script`.
(() => {
    if (window !== window.top || !window.chrome?.webview) return;
    const { properties, fps, volume } = HOST;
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

    // The settings come once, right after `load`. A listener set later hears nothing (recorded).
    addEventListener("load", () => setTimeout(() => {
        const listener = window.wallpaperPropertyListener;
        if (listener?.applyUserProperties) call((given) => listener.applyUserProperties(given), properties);
        if (listener?.applyGeneralProperties) call((given) => listener.applyGeneralProperties(given), { fps });
    }));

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

    // Nobody has chosen a folder: there is no way to yet.
    window.wallpaperRequestRandomFileForProperty = (name, answer) => answer?.(name, "");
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
