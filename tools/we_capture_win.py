#!/usr/bin/env python3
"""Record native Wallpaper Engine on Windows as a reference video.

    tools/we_capture_win.py 2992022633 3326873240 --seconds 12

The Windows counterpart of `we_capture.py` (Proton on Hyprland), writing the
same kind of clip, <out>/<id>.mkv: x264 RGB at `--crf`, the canvas fitted
inside `--max`, recorded at `--fps`, which is what `we_compare.py` reads.

WE plays in its `-playInWindow` mode, borderless, and only that window is
recorded, through Windows Graphics Capture (ffmpeg's `gfxcapture`): other
windows in front of it are not in the clip, and nothing is injected anywhere.
The window does take the foreground when it opens.

WE only shows a pop-out once it has drawn into it, so a clip of a freshly
opened window starts after the wallpaper's first frame and `we_compare.py` has
no start to align to. So each wallpaper gets a fresh WE process showing a
lead-in (WE's own `beach`), the recording starts, the window is switched to the
wallpaper, and the clip is trimmed to the black WE shows while it loads (1-2 s)
and the first frame after it (`capture`). Whether WE restarts `g_Time` on that
switch is an assumption until a clip has been scored against our renderer. WE
must not already be running: the tool refuses rather than take the user's own
instance down. While it runs, WE's `config.json` has
`playbackfullscreen`/`playbackmaximized` set to "run", or WE would freeze the
pop-out whenever another window is maximized or fullscreen, and
`audioinputvolume` is 0: audio-reactive scripts then sit at their silent values,
which is what our renderer (no audio) draws, whatever the machine is playing
(3326873240's text scales 0.8-1.2x with audio). The original file is put back,
byte for byte, once WE has exited.

A scene with `cameraparallax` follows the cursor, so on those the cursor is
parked at `--cursor` (the window's centre, parallax at rest, which is what our
renderer draws) from just before the switch to the end of the recording, and put
back where it was afterwards; a move made meanwhile is undone and reported.
Other scenes leave the cursor alone. When the machine is in use,
`--skip-parallax` leaves parallax scenes out, and `--free-cursor` records them
without touching the cursor, writing where it was, as fractions of the window,
to <id>.cursor.csv: such a clip is offset by the parallax, so it shows what a
scene does but does not score against ours pixel for pixel.

Needs: ffmpeg 8+ with `gfxcapture` (`--ffmpeg`, or on PATH), ffprobe beside it.
"""

import argparse
import ctypes
import os
import re
import shutil
import subprocess
import sys
import time
import winreg
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from we_capture import scene_general, user_value, window_size  # noqa: E402

TITLE = "wecap"
WE_EXES = ("wallpaper64.exe", "wallpaper32.exe")

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.FindWindowW.restype = wintypes.HWND
user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.IsWindow.argtypes = [wintypes.HWND]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                wintypes.UINT]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.AdjustWindowRectEx.argtypes = [ctypes.POINTER(wintypes.RECT), wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE = 0x0002, 0x0004, 0x0010
WS_OVERLAPPEDWINDOW = 0x00CF0000


def steam_root():
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
        return Path(winreg.QueryValueEx(key, "SteamPath")[0])


def library_roots(steam):
    """Every Steam library folder, from libraryfolders.vdf (the default one first)."""
    roots = [steam]
    vdf = steam / "steamapps/libraryfolders.vdf"
    if vdf.exists():
        for path in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text(encoding="utf-8", errors="replace")):
            root = Path(path.replace("\\\\", "\\"))
            if root not in roots:
                roots.append(root)
    return roots


def find_dir(roots, relative):
    for root in roots:
        if (root / relative).exists():
            return root / relative
    return None


def resolve_wallpaper(arg, workshop):
    path = Path(arg)
    if not path.exists() and workshop is not None:
        path = workshop / arg
    project = path.resolve() / "project.json"
    if not project.exists():
        sys.exit(f"{arg}: no project.json (not a wallpaper directory or workshop id)")
    return project.parent.name, project


def we_running():
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, errors="replace").stdout.lower()
    return [exe for exe in WE_EXES if f'"{exe}"' in out]


def stop_we():
    """Ask WE to close, then insist: it is our own instance, started for one clip."""
    for force in (False, True):
        for exe in we_running():
            subprocess.run(["taskkill", "/IM", exe, *(["/F"] if force else [])], capture_output=True)
        for _ in range(20):
            if not we_running():
                return
            time.sleep(0.25)


def set_playback_run(config, mute):
    """Lift the pause rules, and with `mute` zero WE's audio input; how many pause rules were lifted."""
    text = config.read_text(encoding="utf-8-sig")
    changed, count = re.subn(r'("playback(?:fullscreen|maximized)"\s*:\s*)"pause"', r'\1"run"', text)
    if mute:
        changed = re.sub(r'("audioinputvolume"\s*:\s*)\d+', r'\g<1>0', changed)
    if changed != text:
        config.write_text(changed, encoding="utf-8")
    return count


def wait_for_window(seconds):
    """The pop-out's handle, as soon as it exists: the clip must start before WE's first frame."""
    deadline = time.monotonic() + seconds
    next_check = time.monotonic() + 1
    while time.monotonic() < deadline:
        hwnd = user32.FindWindowW(None, TITLE)
        if hwnd:
            return hwnd
        if time.monotonic() > next_check:  # tasklist is slow; asking it every poll would delay the start
            if not we_running():
                return None
            next_check = time.monotonic() + 1
        time.sleep(0.01)
    return None


def client_size(hwnd):
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    return rect.right - rect.left, rect.bottom - rect.top


def frame_size():
    """What a framed window adds around its client area (16x39 on Windows 11 at 100 %).

    `-borderless` drops the frame but keeps the outer size the framed window would
    have had, so asking for 1920x1080 draws into 1936x1119. Asking for the size less
    this gets it exactly, with nothing to fix after the window is up, when the clip
    has to be recording already.
    """
    rect = wintypes.RECT(0, 0, 0, 0)
    user32.AdjustWindowRectEx(ctypes.byref(rect), WS_OVERLAPPEDWINDOW, False, 0)
    return rect.right - rect.left, rect.bottom - rect.top


def fit_client(hwnd, width, height):
    """Resize the window to exactly `width`x`height` of drawing area, if it is not already."""
    for _ in range(4):
        got = client_size(hwnd)
        if got == (width, height):
            break
        outer = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(outer))
        frame = (outer.right - outer.left - got[0], outer.bottom - outer.top - got[1])
        user32.SetWindowPos(hwnd, None, 0, 0, width + frame[0], height + frame[1],
                            SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE)
        time.sleep(0.5)
    return client_size(hwnd)


def cursor_pos():
    point = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(point))
    return point.x, point.y


def window_point(hwnd, fraction):
    """The screen position at `fraction` (x, y) of the window's drawing area."""
    width, height = client_size(hwnd)
    point = wintypes.POINT(round(width * fraction[0]), round(height * fraction[1]))
    user32.ClientToScreen(hwnd, ctypes.byref(point))
    return point.x, point.y


def hold_cursor(recorder, target):
    """Keep the cursor on `target` until the recording ends; how many times it had to be put back."""
    moves = 0
    user32.SetCursorPos(*target)
    while recorder.poll() is None:
        if cursor_pos() != target:
            moves += 1
            user32.SetCursorPos(*target)
        time.sleep(0.02)
    return moves


def watch_cursor(recorder, hwnd, path, moves=()):
    """Write the cursor's place in the window, `seconds,x,y`, whenever it moves, until the recording ends.

    `moves` are places to put it at, `(seconds, x, y)`, soonest first."""
    moves = list(moves)
    (left, top), (right, bottom) = window_point(hwnd, (0, 0)), window_point(hwnd, (1, 1))
    began, last = time.monotonic(), None
    with open(path, "w") as out:
        while recorder.poll() is None:
            if moves and time.monotonic() - began >= moves[0][0]:
                user32.SetCursorPos(*window_point(hwnd, moves.pop(0)[1:]))
            now = cursor_pos()
            if now != last:
                last = now
                x, y = (now[0] - left) / max(right - left, 1), (now[1] - top) / max(bottom - top, 1)
                out.write(f"{time.monotonic() - began:.3f},{x:.4f},{y:.4f}\n")
            time.sleep(0.02)


def open_wallpaper(args, project, size, log):
    """Open `project` in the pop-out: starts WE if it is not running, else switches the window's wallpaper."""
    frame = frame_size()
    subprocess.Popen(
        [str(args.we / "wallpaper64.exe"), "-control", "openWallpaper", "-file", str(project), "-playInWindow", TITLE,
         "-width", str(size[0] - frame[0]), "-height", str(size[1] - frame[1]), "-borderless"],
        cwd=args.we, stdout=log, stderr=log,
    )


def last_pts(ffprobe, clip):
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
                          "-of", "csv=p=0", str(clip)], capture_output=True, text=True).stdout
    return max(float(line.strip().rstrip(",")) for line in out.split())


def frame_stats(ffmpeg, clip, seconds):
    """(pts, mean luma, mean absolute change from the previous frame) over the clip's first `seconds`, at 1/10 size."""
    def per_frame(chain):
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-v", "error", "-t", str(seconds), "-i", str(clip), "-vf",
             f"scale=192:108:flags=area,format=gray,{chain}signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
             "-f", "null", "-"],
            capture_output=True, text=True,
        ).stdout
        return dict(zip((float(v) for v in re.findall(r"pts_time:([0-9.]+)", out)),
                        (float(v) for v in re.findall(r"YAVG=([0-9.]+)", out))))
    luma, jump = per_frame(""), per_frame("tblend=all_mode=difference,")
    return [(t, luma[t], jump.get(t, 0.0)) for t in sorted(luma)]


BLACK = 2.0  # mean luma (0-255) below which a frame is WE's empty window, not a wallpaper
MOVED = 1.0  # mean absolute change that is a new picture, not compression noise


def first_frame(stats, switch):
    """WE's first frame of the wallpaper, and the black frames recorded before it.

    Between the switch and that frame WE shows an empty, black window while it loads
    (1-2 s): the first frame is the first one to change after that black. With no
    black at all, the largest change after the switch stands in for it.
    """
    after = [s for s in stats if s[0] >= switch - 0.5]
    dark = next((i for i, (_, luma, _) in enumerate(after) if luma < BLACK), None)
    if dark is None:
        t = max(after[1:], key=lambda s: s[2])[0] if len(after) > 1 else None
        return t, []
    first = next((s for s in after[dark + 1:] if s[2] > MOVED or s[1] >= BLACK), None)
    if first is None:
        return None, []
    return first[0], [t for t, _, _ in after[dark:] if t < first[0]]


def capture(wallpaper, args):
    """One clip: lead-in in the pop-out, recording, switch to the wallpaper, trim to its first frame.

    A freshly opened pop-out is only shown once WE has drawn into it, so a recording
    can never start before a wallpaper's first frame. Switching a window that is
    already being recorded can: WE blanks it while it loads, then draws. The clip is
    trimmed to start inside that black, up to `--pre` s before the first frame —
    black, then the wallpaper, the shape a Proton clip has and `we_compare.py`
    expects (it takes the largest jump in the first 4 s). Every wallpaper gets a
    fresh WE process and the same lead-in, so whatever WE carries across a switch
    is the same for every clip.
    """
    ident, project = resolve_wallpaper(wallpaper, args.workshop)
    general = scene_general(project)
    size = window_size(general, args.max)
    parallax = bool(user_value(general.get("cameraparallax")))
    if parallax and args.skip_parallax:
        print(f"{ident}: skipped (cameraparallax)", flush=True)
        return
    stop_we()
    log = open(args.out / f"{ident}.we.log", "w")
    open_wallpaper(args, args.lead_in, size, log)
    hwnd = wait_for_window(90)
    if not hwnd:
        print(f"{ident}: WE {'exited' if not we_running() else 'opened no window'} on the lead-in", flush=True)
        return
    got = fit_client(hwnd, *size)
    time.sleep(args.settle)

    raw = args.out / f"{ident}.raw.mkv"
    raw.unlink(missing_ok=True)
    ff_log = open(args.out / f"{ident}.ffmpeg.log", "w")
    recorder = subprocess.Popen(
        [args.ffmpeg, "-y", "-hide_banner", "-filter_complex",
         f"gfxcapture=hwnd={hwnd}:capture_cursor=0:max_framerate={args.fps},hwdownload,format=bgra",
         "-t", str(args.lead + args.load + args.seconds), "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast",
         str(raw)],
        stdout=ff_log, stderr=ff_log,
    )
    # Switch only once frames are being written, so the lead-in is really in the clip.
    deadline = time.monotonic() + 10
    while recorder.poll() is None and time.monotonic() < deadline and (not raw.exists() or raw.stat().st_size < 4096):
        time.sleep(0.05)
    time.sleep(args.lead)
    home, moves = cursor_pos(), 0
    if parallax and not args.free_cursor and not args.moves:
        user32.SetCursorPos(*window_point(hwnd, args.cursor))  # before the switch, so WE never sees it elsewhere
    open_wallpaper(args, project, size, log)
    if args.moves:
        watch_cursor(recorder, hwnd, args.out / f"{ident}.cursor.csv", args.moves)
        user32.SetCursorPos(*home)
    elif parallax and args.free_cursor:
        watch_cursor(recorder, hwnd, args.out / f"{ident}.cursor.csv")
    elif parallax:
        moves = hold_cursor(recorder, window_point(hwnd, args.cursor))
        user32.SetCursorPos(*home)
    recorder.wait()
    alive = bool(user32.IsWindow(hwnd)) and bool(we_running())
    raw_end = raw.stat().st_mtime if raw.exists() else None  # the wall clock at the raw recording's last frame

    ff_log.close()
    if not raw.exists():
        print(f"{ident}: nothing recorded (see {ident}.ffmpeg.log)", flush=True)
        return
    notes = [f"window came up {got[0]}x{got[1]}" if got != size else "",
             "WE died while recording" if not alive else "",
             f"cursor moved {moves}x while parked" if moves else ""]
    args.trims.append(args.trimmer.submit(trim, ident, raw, raw_end, size, notes, args))


def trim(ident, raw, raw_end, size, notes, args):
    """Cut the raw recording to the wallpaper's first frame and encode it, while the next wallpaper loads and records.

    On four threads, so that the capture it runs beside keeps its frame rate.
    """
    stats = frame_stats(args.ffmpeg, raw, args.lead + args.load + 1)
    cut, blacks = first_frame(stats, args.lead) if stats else (None, [])
    if cut is None:
        print(f"{ident}: no first frame within {args.load:.0f} s of the switch (see {raw.name})", flush=True)
        return
    # Start on a black frame when there is one, so the lead-in never reaches the clip. *On* one: while WE loads
    # the capture delivers nothing (3326873240: two black frames, then 0.7 s without a frame), so a start between
    # frames would make the wallpaper's first frame the clip's first, and leave nothing to find it by.
    early = [t for t in blacks if t <= cut - args.pre]
    start = max(early) if early else min(blacks) if blacks else max(cut - args.pre, 0.0)
    black_from = blacks[0] if blacks else None
    clip = args.out / f"{ident}.mkv"
    subprocess.run(
        [args.ffmpeg, "-y", "-hide_banner", "-v", "error", "-ss", f"{max(start - 0.001, 0):.4f}", "-i", str(raw),
         "-t", str(cut - start + args.seconds), "-c:v", "libx264rgb", "-crf", str(args.crf), "-preset", "veryfast",
         "-threads", "4", str(clip)],
        check=True,
    )
    # we_compare.py pins the scripts' clock (`SIMULATE_CLOCK`) as mtime - last frame + first frame, taking the
    # mtime as the wall clock at the clip's last frame: true of a clip written as it records, not of a trimmed one.
    ffprobe = str(Path(args.ffmpeg).with_name("ffprobe" + Path(args.ffmpeg).suffix))
    raw_start = raw_end - last_pts(ffprobe, raw)
    last_wall = raw_start + start + last_pts(ffprobe, clip)
    os.utime(clip, (last_wall, last_wall))
    if not args.keep_raw:
        raw.unlink()
    notes = [*notes,
             "no black between lead-in and wallpaper: first frame is the largest change" if black_from is None else "",
             f"only {cut - start:.2f} s before the first frame" if cut - start < args.pre - 0.05 else ""]
    note = "; ".join(n for n in notes if n)
    print(f"{ident}: {size[0]}x{size[1]}, WE's first frame {cut - args.lead:.2f} s after the switch -> {clip}"
          + (f"  ({note})" if note else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("wallpapers", nargs="+", help="workshop ids or wallpaper directories")
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--fps", type=int, default=45)
    parser.add_argument("--crf", type=int, default=18, help="x264 quality, 0 for lossless")
    parser.add_argument("--max", default="1920x1080", help="largest window, WxH; the canvas is fitted inside it")
    parser.add_argument("--out", type=Path, default=Path("papers/_we_captures/windows_1080p"))
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"), help="ffmpeg with gfxcapture (default: PATH)")
    parser.add_argument("--skip-parallax", action="store_true", help="leave out scenes with cameraparallax on")
    parser.add_argument("--free-cursor", action="store_true",
                        help="record parallax scenes without moving the cursor, logging where it was")
    parser.add_argument("--cursor", default="0.5,0.5",
                        help="where a parallax scene's cursor is parked, as fractions of the window")
    parser.add_argument("--moves", default="",
                        help="put the cursor at places in the window at times after the switch, `seconds:x,y;...`")
    parser.add_argument("--lead-in", default="beach",
                        help="wallpaper shown before each switch: a directory, workshop id, or WE default project")
    parser.add_argument("--lead", type=float, default=1.0, help="seconds of lead-in recorded before the switch")
    parser.add_argument("--load", type=float, default=8.0, help="seconds allowed for WE to load the wallpaper")
    parser.add_argument("--pre", type=float, default=0.5, help="seconds of lead-in kept before the cut")
    parser.add_argument("--settle", type=float, default=2.0, help="seconds the lead-in plays before recording")
    parser.add_argument("--keep-raw", action="store_true", help="keep the lossless untrimmed recording")
    parser.add_argument("--audio", action="store_true",
                        help="let WE hear the machine's audio (by default its input volume is 0 while recording)")
    args = parser.parse_args()

    if not args.ffmpeg:
        sys.exit("no ffmpeg: pass --ffmpeg or put one with gfxcapture on PATH")
    roots = library_roots(steam_root())
    args.we = find_dir(roots, "steamapps/common/wallpaper_engine")
    args.workshop = find_dir(roots, "steamapps/workshop/content/431960")
    if args.we is None or not (args.we / "wallpaper64.exe").exists():
        sys.exit("Wallpaper Engine not found in any Steam library")
    if we_running():
        sys.exit(f"Wallpaper Engine is already running ({', '.join(we_running())}): quit it first")
    defaults = args.we / "projects/defaultprojects" / args.lead_in
    args.lead_in = (defaults if defaults.exists() else Path(resolve_wallpaper(args.lead_in, args.workshop)[1].parent))
    args.lead_in = args.lead_in / "project.json"
    args.max = tuple(int(v) for v in args.max.split("x"))
    args.cursor = tuple(float(v) for v in args.cursor.split(","))
    args.moves = [tuple(float(v) for v in move.replace(":", ",").split(",")) for move in args.moves.split(";") if move]
    args.out.mkdir(parents=True, exist_ok=True)

    config = args.we / "config.json"
    original = config.read_bytes()
    args.trims = []
    try:
        if not set_playback_run(config, not args.audio):
            print("config.json: no paused playback rule to lift", flush=True)
        with ThreadPoolExecutor(1) as args.trimmer:
            for wallpaper in args.wallpapers:
                capture(wallpaper, args)
        for trimmed in args.trims:
            trimmed.result()  # raises what went wrong in it, once every clip is written
    finally:
        stop_we()
        config.write_bytes(original)


if __name__ == "__main__":
    main()
