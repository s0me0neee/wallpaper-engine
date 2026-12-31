//! The desktop background on Windows: a child of Explorer's own desktop window, between its picture and its icons.
//!
//! Explorer makes room there when told `0x052C`, which nothing documents and every live wallpaper uses. Since 24H2 `Progman`
//! holds the icons and the picture as two children, and a wallpaper goes between them; before, a `WorkerW` appeared behind the
//! window with the icons, and a wallpaper goes into it (plan.md §4.54).

use super::{PauseFor, Standing};
use anyhow::{Context, Result, bail};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{COLORREF, HANDLE, HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS, DWMWINDOWATTRIBUTE, DwmGetWindowAttribute};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MapWindowPoints, MonitorFromPoint,
    MonitorFromWindow, ScreenToClient,
};
use windows::Win32::System::StationsAndDesktops::{CloseDesktop, DESKTOP_ACCESS_FLAGS, DESKTOP_CONTROL_FLAGS, OpenInputDesktop};
use windows::Win32::System::SystemInformation::GetTickCount64;
use windows::Win32::System::Threading::GetCurrentProcessId;
use windows::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, GetAsyncKeyState, VK_LBUTTON};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, FindWindowExW, FindWindowW, GA_ROOT, GWL_EXSTYLE, GWL_STYLE, GetAncestor, GetClassNameW, GetClientRect,
    GetCursorPos, GetParent, GetPropW, GetWindowLongPtrW, GetWindowRect, GetWindowThreadProcessId, InternalGetWindowText, IsIconic, IsWindowVisible,
    LWA_ALPHA, PostMessageW, SMTO_NORMAL, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SendMessageTimeoutW,
    SetLayeredWindowAttributes, SetParent, SetPropW, SetWindowLongPtrW, SetWindowPos, SetWindowTextW, ShowWindow, WM_CLOSE,
    WS_CHILD, WS_CLIPCHILDREN, WS_CLIPSIBLINGS, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_NOREDIRECTIONBITMAP, WS_EX_TRANSPARENT,
    WINDOW_EX_STYLE, WindowFromPoint,
};
use windows::core::{BOOL, HSTRING, PCWSTR, w};
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::window::{Window, WindowAttributes};

/// How often to look at what is in front.
pub const LOOK_EVERY: Duration = Duration::from_millis(250);
/// How long Explorer may take to have a desktop, which it does not while it starts.
const PATIENCE: Duration = Duration::from_secs(30);
/// What marks a window as a wallpaper of ours on the desktop, with when it came there; and one that is an ordinary window.
const MARK: PCWSTR = w!("wallpaper-engine.desktop");
const WINDOW_MARK: PCWSTR = w!("wallpaper-engine.window");
/// Which wallpaper is in such a window.
const WINDOW_NAME: PCWSTR = w!("wallpaper-engine.name");

pub fn handle(window: &Window) -> Result<HWND> {
    let RawWindowHandle::Win32(handle) = window.window_handle().context("the window has no handle")?.as_raw() else {
        bail!("the window is not one of Windows'");
    };
    Ok(HWND(handle.hwnd.get() as *mut core::ffi::c_void))
}

fn has(window: HWND, style: WINDOW_EX_STYLE) -> bool {
    // Safety: as in `place`.
    let styles = unsafe { GetWindowLongPtrW(window, GWL_EXSTYLE) };
    isize::try_from(style.0).is_ok_and(|style| styles & style != 0)
}

/// The window a wallpaper goes into, and the one it goes right behind.
fn place() -> Option<(HWND, Option<HWND>)> {
    // Safety: here and below, calls that take windows by handle fail on one that is gone.
    unsafe {
        let progman = FindWindowW(w!("Progman"), None).ok()?;
        for step in [0, 1] {
            SendMessageTimeoutW(progman, 0x052C, WPARAM(0xD), LPARAM(step), SMTO_NORMAL, 1000, None);
        }
        let icons = |of: HWND| FindWindowExW(Some(of), None, w!("SHELLDLL_DefView"), None).ok();
        let raised = has(progman, WS_EX_NOREDIRECTIONBITMAP);
        if let Some(icons) = icons(progman).filter(|_| raised) {
            return Some((progman, Some(icons)));
        }
        let holds_icons = tops().into_iter().find(|&top| icons(top).is_some())?;
        FindWindowExW(None, Some(holds_icons), w!("WorkerW"), None).ok().map(|worker| (worker, None))
    }
}

/// Every top-level window, front to back.
fn tops() -> Vec<HWND> {
    unsafe extern "system" fn keep(window: HWND, list: LPARAM) -> BOOL {
        // Safety: `list` is the vector below, which outlives the enumeration.
        unsafe { (*(list.0 as *mut Vec<HWND>)).push(window) };
        BOOL(1)
    }
    let mut list: Vec<HWND> = Vec::new();
    // Safety: as above.
    let _ = unsafe { EnumWindows(Some(keep), LPARAM(&raw mut list as isize)) };
    list
}

fn class(window: HWND) -> String {
    let mut name = [0; 64];
    // Safety: writes no more than the buffer holds.
    let length = unsafe { GetClassNameW(window, &mut name) };
    String::from_utf16_lossy(&name[..usize::try_from(length).unwrap_or(0)])
}

/// Put `window`, not shown yet, behind the desktop's icons, by the name others will know it by.
pub fn attach(window: &Window, name: &str) -> Result<()> {
    let window = handle(window)?;
    let started = Instant::now();
    let (host, front) = loop {
        match place() {
            Some(place) => break place,
            None if started.elapsed() > PATIENCE => bail!("Explorer has no desktop to put a wallpaper on"),
            None => std::thread::sleep(LOOK_EVERY),
        }
    };
    // Safety: `window` is ours and alive.
    unsafe {
        SetWindowTextW(window, &HSTRING::from(name)).context("naming the window")?;
        // The mouse passes through to the desktop: to the icons, and to Explorer's menu.
        let behaviour = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE;
        SetWindowLongPtrW(window, GWL_EXSTYLE, isize::try_from(behaviour.0)?);
        SetLayeredWindowAttributes(window, COLORREF(0), 255, LWA_ALPHA).context("making the window opaque")?;
        SetWindowLongPtrW(window, GWL_STYLE, isize::try_from((WS_CHILD | WS_CLIPCHILDREN | WS_CLIPSIBLINGS).0)?);
        let _ = EnableWindow(window, false);
        SetParent(window, Some(host)).context("putting the window on the desktop")?;
        SetPropW(window, MARK, Some(now())).context("marking the window")?;
        fill(window, host)?;
        SetWindowPos(window, front, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE)
            .context("putting the window behind the icons")?;
        let _ = ShowWindow(window, SW_SHOWNOACTIVATE);
    }
    println!("  on the desktop, {}", if front.is_some() { "between the icons and the picture" } else { "in the window behind the icons" });
    Ok(())
}

/// The main screen, and the part of a screen that windows are maximized to.
fn screen(of: Option<HWND>) -> Option<(RECT, RECT)> {
    let mut info = MONITORINFO { cbSize: u32::try_from(size_of::<MONITORINFO>()).ok()?, ..Default::default() };
    // Safety: `info` says how large it is.
    unsafe {
        let monitor = of.map_or_else(|| MonitorFromPoint(POINT::default(), MONITOR_DEFAULTTOPRIMARY), |of| MonitorFromWindow(of, MONITOR_DEFAULTTONEAREST));
        GetMonitorInfoW(monitor, &raw mut info).as_bool().then_some((info.rcMonitor, info.rcWork))
    }
}

/// Cover the main screen, whatever size it has now.
fn fill(window: HWND, host: HWND) -> Result<()> {
    let (screen, _) = screen(None).context("no monitor to put a wallpaper on")?;
    let mut corner = [POINT { x: screen.left, y: screen.top }];
    // Safety: as in `place`.
    unsafe {
        MapWindowPoints(None, Some(host), &mut corner);
        SetWindowPos(window, None, corner[0].x, corner[0].y, screen.right - screen.left, screen.bottom - screen.top, SWP_NOACTIVATE | SWP_NOZORDER)
            .context("covering the screen")
    }
}

/// The wallpapers of ours there are on the desktop.
fn ours() -> Vec<HWND> {
    let mut found = Vec::new();
    for top in tops().into_iter().filter(|&top| is_desktop(&class(top))) {
        let mut last = None;
        // Safety: as in `place`.
        while let Ok(child) = unsafe { FindWindowExW(Some(top), last, None, None) } {
            if !unsafe { GetPropW(child, MARK) }.is_invalid() {
                found.push(child);
            }
            last = Some(child);
        }
    }
    found
}

/// The names of the wallpapers playing on the desktop.
pub fn playing() -> Vec<String> {
    let name = |window| {
        let mut name = [0; 1024];
        // Safety: writes no more than the buffer holds. `GetWindowText` would ask the other process.
        let length = unsafe { InternalGetWindowText(window, &mut name) };
        String::from_utf16_lossy(&name[..usize::try_from(length).unwrap_or(0)])
    };
    ours().into_iter().map(name).collect()
}

/// Ask the wallpapers on the desktop to end; with `after`, those that were there before it. One that came later will ask us.
pub fn end(after: Option<HWND>) {
    close(ours(), MARK, after);
}

fn close(windows: Vec<HWND>, mark: PCWSTR, after: Option<HWND>) {
    // Safety: here and below, as in `place`.
    let since = |window| unsafe { GetPropW(window, mark) }.0 as usize;
    for window in windows {
        if after.is_none_or(|after| window != after && since(window) <= since(after)) {
            let _ = unsafe { PostMessageW(Some(window), WM_CLOSE, WPARAM(0), LPARAM(0)) };
        }
    }
}

/// The time, for a mark: never nothing, and later for what comes later, in whichever process.
fn now() -> HANDLE {
    // Safety: asks for the time.
    let ticks = unsafe { GetTickCount64() };
    HANDLE(usize::try_from(ticks).unwrap_or(usize::MAX).max(1) as *mut core::ffi::c_void)
}

/// A wallpaper's name, for a mark.
fn named(name: &str) -> HANDLE {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    name.hash(&mut hasher);
    HANDLE(usize::try_from(hasher.finish()).unwrap_or(usize::MAX).max(1) as *mut core::ffi::c_void)
}

/// The ordinary windows that show the wallpaper `name`.
fn windows_of(name: &str) -> Vec<HWND> {
    let name = named(name);
    tops().into_iter().filter(|&top| unsafe { GetPropW(top, WINDOW_NAME) } == name).collect()
}

/// Let others know what is in an ordinary window, and show one that takes another's place: behind that one, which covers it
/// until it has something to show.
pub fn mark(window: &Window, standing: &Standing) {
    if let Ok(window) = handle(window) {
        let before = windows_of(&standing.name).into_iter().next();
        unsafe {
            if !IsWindowVisible(window).as_bool() {
                let _ = SetWindowPos(window, before, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
            }
            let _ = SetPropW(window, WINDOW_MARK, Some(now()));
            let _ = SetPropW(window, WINDOW_NAME, Some(named(&standing.name)));
        }
    }
}

/// With `in_place`, a window as large and where the one before it is, which does not take the keyboard from whoever has it.
pub fn placed(attributes: WindowAttributes, standing: &Standing) -> WindowAttributes {
    let Some(before) = windows_of(&standing.name).into_iter().next().filter(|_| standing.in_place) else { return attributes };
    let (mut outer, mut inner) = (RECT::default(), RECT::default());
    let known = unsafe { GetWindowRect(before, &raw mut outer).and_then(|()| GetClientRect(before, &raw mut inner)) }.is_ok();
    if !known || inner.right <= 0 || unsafe { IsIconic(before) }.as_bool() {
        return attributes;
    }
    attributes
        .with_position(PhysicalPosition::new(outer.left, outer.top))
        .with_inner_size(PhysicalSize::new(inner.right, inner.bottom))
        .with_active(false)
        // Until `mark`.
        .with_visible(false)
}

fn is_desktop(class: &str) -> bool {
    matches!(class, "Progman" | "WorkerW")
}

/// What of a screen a window takes up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Extent {
    Some,
    /// All that the taskbar leaves.
    Maximized,
    Full,
}

fn extent(window: RECT, screen: RECT, work: RECT) -> Extent {
    let covers = |part: RECT| window.left <= part.left && window.top <= part.top && window.right >= part.right && window.bottom >= part.bottom;
    if covers(screen) {
        Extent::Full
    } else if covers(work) {
        Extent::Maximized
    } else {
        Extent::Some
    }
}

fn attribute<T: Default>(window: HWND, which: DWMWINDOWATTRIBUTE) -> Option<T> {
    let mut value = T::default();
    // Safety: writes no more than `value` holds.
    unsafe { DwmGetWindowAttribute(window, which, (&raw mut value).cast(), u32::try_from(size_of::<T>()).ok()?) }.ok()?;
    Some(value)
}

/// How much of its screen another program's window hides, when it does.
fn hides(window: HWND) -> Extent {
    let mut process = 0;
    // Safety: as in `place`.
    unsafe {
        // Overlays lie over the whole screen and are see-through to the mouse too.
        let overlay = has(window, WS_EX_TRANSPARENT);
        GetWindowThreadProcessId(window, Some(&raw mut process));
        if overlay || !IsWindowVisible(window).as_bool() || IsIconic(window).as_bool() || process == GetCurrentProcessId() {
            return Extent::Some;
        }
    }
    // On another virtual desktop, or an app that is suspended.
    if attribute::<u32>(window, DWMWA_CLOAKED).is_none_or(|cloaked| cloaked != 0) {
        return Extent::Some;
    }
    let class = class(window);
    if is_desktop(&class) || matches!(class.as_str(), "Shell_TrayWnd" | "Shell_SecondaryTrayWnd") {
        return Extent::Some;
    }
    // Without the invisible borders that `GetWindowRect` counts.
    let Some(rect) = attribute::<RECT>(window, DWMWA_EXTENDED_FRAME_BOUNDS) else { return Extent::Some };
    screen(Some(window)).map_or(Extent::Some, |(screen, work)| extent(rect, screen, work))
}

/// Whether the screen is locked, or asks for permission.
fn locked() -> bool {
    // Safety: closes what it opens.
    unsafe {
        let desktop = OpenInputDesktop(DESKTOP_CONTROL_FLAGS(0), false, DESKTOP_ACCESS_FLAGS(1));
        desktop.map(|desktop| CloseDesktop(desktop)).is_err()
    }
}

/// Looks after a window once it shows its first picture.
pub struct Watch {
    window: HWND,
    /// `None` for an ordinary window.
    pause: Option<PauseFor>,
    looked: Option<Instant>,
    hidden: bool,
    held: bool,
}

impl Watch {
    pub fn new(window: &Window, pause: Option<PauseFor>, standing: Option<&Standing>) -> Option<Self> {
        let window = handle(window).ok()?;
        if pause.is_some() {
            // The wallpaper before stays until there is something to see of this one.
            end(Some(window));
        } else if let Some(standing) = standing.filter(|standing| standing.in_place) {
            close(windows_of(&standing.name), WINDOW_MARK, Some(window));
        }
        Some(Watch { window, pause, looked: None, hidden: false, held: false })
    }

    /// Whether there is no use in drawing: for a window, that it is minimized; for a wallpaper, that a game or an app hides it.
    #[expect(clippy::unnecessary_wraps, reason = "elsewhere the window server tells, and this does not")]
    pub fn hidden(&mut self) -> Option<bool> {
        if self.looked.is_some_and(|looked| looked.elapsed() < LOOK_EVERY) {
            return Some(self.hidden);
        }
        self.looked = Some(Instant::now());
        self.hidden = match self.pause {
            // Safety: as in `place`.
            None => unsafe { IsIconic(self.window) }.as_bool(),
            Some(pause) => {
                self.keep_size();
                locked() || self.covered(pause)
            }
        };
        Some(self.hidden)
    }

    /// Something that fills a screen is a game or a film, whichever screen it is on; a maximized window matters on this one.
    fn covered(&self, pause: PauseFor) -> bool {
        // Safety: as in `place`.
        let monitor = |window| unsafe { MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST) };
        pause != PauseFor::Never
            && tops().into_iter().any(|top| match hides(top) {
                Extent::Full => true,
                Extent::Maximized => pause == PauseFor::Maximized && monitor(top) == monitor(self.window),
                Extent::Some => false,
            })
    }

    fn keep_size(&self) {
        let mut inside = RECT::default();
        // Safety: as in `place`.
        let known = unsafe { GetClientRect(self.window, &raw mut inside) }.is_ok();
        let Some((screen, _)) = screen(None).filter(|_| known) else { return };
        if (inside.right, inside.bottom) != (screen.right - screen.left, screen.bottom - screen.top)
            && let Ok(host) = unsafe { GetParent(self.window) }
            && let Err(error) = fill(self.window, host)
        {
            eprintln!("  {error:#}");
        }
    }

    /// Where on a wallpaper the pointer is, and whether it presses on the desktop there. The mouse itself goes to Explorer.
    pub fn pointer(&mut self) -> Option<((i32, i32), bool)> {
        self.pause?;
        let (mut at, mut inside) = (POINT::default(), RECT::default());
        // Safety: as in `place`.
        unsafe {
            GetCursorPos(&raw mut at).ok()?;
            let down = GetAsyncKeyState(i32::from(VK_LBUTTON.0)) < 0;
            // What began on a window is that window's, wherever it is dragged to.
            self.held = down && (self.held || is_desktop(&class(GetAncestor(WindowFromPoint(at), GA_ROOT))));
            GetClientRect(self.window, &raw mut inside).ok()?;
            ScreenToClient(self.window, &raw mut at).as_bool().then_some(())?;
        }
        ((0..inside.right).contains(&at.x) && (0..inside.bottom).contains(&at.y)).then_some(((at.x, at.y), self.held))
    }
}

/// Start over, for Explorer took the window with it when it ended. The new one waits for the next desktop.
pub fn again() -> Result<()> {
    println!("  the desktop is gone; starting over");
    let program = std::env::current_exe().context("finding this program")?;
    std::process::Command::new(program).args(std::env::args_os().skip(1)).spawn().context("starting over")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_that_leaves_the_taskbar_is_maximized_and_one_that_does_not_is_full() {
        let rect = |left, top, right, bottom| RECT { left, top, right, bottom };
        let (screen, work) = (rect(0, 0, 1920, 1080), rect(0, 0, 1920, 1032));
        assert_eq!(extent(rect(0, 0, 1920, 1032), screen, work), Extent::Maximized);
        assert_eq!(extent(rect(-8, -8, 1928, 1040), screen, work), Extent::Maximized);
        assert_eq!(extent(rect(0, 0, 1920, 1080), screen, work), Extent::Full);
        assert_eq!(extent(rect(0, 0, 1919, 1032), screen, work), Extent::Some);
        assert_eq!(extent(rect(1920, 0, 3840, 1080), screen, work), Extent::Some);
    }
}
