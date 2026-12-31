//! The window a web wallpaper's page is in, on Windows.

use super::picked::Picked;
use super::{Settings, address, news, origin, picked_origin, runtime, script};
use crate::audio::{Ear, Levels};
use crate::desktop::{self, Presentation, Watch, explorer};
use crate::media::Media;
use crate::project::{self, Project};
use crate::settings::{self, Chosen};
use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};
use webview2_com::Microsoft::Web::WebView2::Win32::{
    COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG, COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_ALLOW,
    COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_DENY_CORS, COREWEBVIEW2_KEY_EVENT_KIND_KEY_DOWN, COREWEBVIEW2_PERMISSION_STATE_DENY, COREWEBVIEW2_WEB_ERROR_STATUS, ICoreWebView2,
    ICoreWebView2_3, ICoreWebView2_4, ICoreWebView2_8, ICoreWebView2Controller, ICoreWebView2Settings3,
};
use webview2_com::{
    AcceleratorKeyPressedEventHandler, AddScriptToExecuteOnDocumentCreatedCompletedHandler, CapturePreviewCompletedHandler,
    CreateCoreWebView2ControllerCompletedHandler, DownloadStartingEventHandler, NavigationCompletedEventHandler,
    NavigationStartingEventHandler, NewWindowRequestedEventHandler, PermissionRequestedEventHandler, ProcessFailedEventHandler,
    WebMessageReceivedEventHandler, take_pwstr,
};
use windows::Win32::Foundation::{HWND, LPARAM, RECT, WPARAM};
use windows::Win32::System::Com::{STGM_CREATE, STGM_WRITE};
use windows::Win32::UI::Input::KeyboardAndMouse::VK_ESCAPE;
use windows::Win32::UI::Shell::SHCreateStreamOnFileEx;
use windows::Win32::UI::WindowsAndMessaging::{EnumChildWindows, GetClassNameW, PostMessageW, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE};
use windows::core::{BOOL, HSTRING, Interface, PWSTR};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

/// WE calls a page's audio listener thirty times a second.
const HEARD_EVERY: Duration = Duration::from_nanos(1_000_000_000 / 30);
/// How often to look at the player and the window otherwise.
const LOOK_EVERY: Duration = Duration::from_millis(250);
/// How often to look where the pointer is, for a page on the desktop.
const POINT_EVERY: Duration = Duration::from_millis(16);
/// How much of what goes wrong in a page is worth repeating.
const MOST_LINES: u32 = 30;

/// What the page and the browser have to say.
enum Said {
    Page(String),
    Loaded,
    Failed(String),
    Quit,
}

pub fn run(project: &Project, mut settings: Settings) -> Result<()> {
    let chosen = settings.chosen.take();
    let address = address(project)?;
    let event_loop = desktop::event_loop(if settings.background.is_some() { Presentation::Background } else { Presentation::Window })?;
    let (tell, said) = channel();
    let wake = event_loop.create_proxy();
    let mut app = App {
        project,
        shown: chosen.as_ref().map_or_else(|| project.properties.clone(), |(_, values)| settings::over(&project.properties, values)),
        chosen: chosen.map(|(file, _)| file),
        looked: Instant::now(),
        picked: None,
        settings,
        address,
        tell: Teller { tell, wake },
        said,
        view: None,
        watch: None,
        ear: None,
        audio: false,
        due: Instant::now(),
        media: None,
        lines: 0,
        loaded: None,
        dump: std::env::var_os("SIMULATE_DUMP").map(PathBuf::from),
        failed: None,
    };
    event_loop.run_app(&mut app).context("running the wallpaper's window")?;
    app.failed.map_or(Ok(()), Err)
}

#[derive(Clone)]
struct Teller {
    tell: Sender<Said>,
    wake: EventLoopProxy<()>,
}

impl Teller {
    fn say(&self, said: Said) {
        // Both fail only once the window is on its way out.
        let _ = self.tell.send(said);
        let _ = self.wake.send_event(());
    }
}

struct App<'a> {
    project: &'a Project,
    settings: Settings,
    /// The page's settings as the user has them, and where that may change.
    shown: serde_json::Map<String, Value>,
    chosen: Option<Chosen>,
    looked: Instant,
    picked: Option<Picked>,
    address: String,
    tell: Teller,
    said: Receiver<Said>,
    view: Option<View>,
    /// Looks after the window, once the page is there.
    watch: Option<Watch>,
    /// What the machine is playing, once the page has asked; whether it has, for there may be nothing to hear with.
    ear: Option<Ear>,
    audio: bool,
    /// When it is next told of that.
    due: Instant,
    media: Option<Media>,
    lines: u32,
    /// Since when the page has been there.
    loaded: Option<Instant>,
    dump: Option<PathBuf>,
    failed: Option<anyhow::Error>,
}

struct View {
    window: Window,
    controller: ICoreWebView2Controller,
    page: ICoreWebView2,
    paused: bool,
    muted: bool,
    /// Where the page was last told the pointer is, and whether it presses.
    pointer: ((i32, i32), bool),
}

impl View {
    fn post(&self, message: &Value) {
        // Safety: a call on the thread the browser was made on. One that fails is a page that is gone.
        let _ = unsafe { self.page.PostWebMessageAsJson(&HSTRING::from(message.to_string())) };
    }

    fn fill(&self, size: PhysicalSize<u32>) -> Result<()> {
        let (right, bottom) = (i32::try_from(size.width)?, i32::try_from(size.height)?);
        // Safety: as above.
        unsafe { self.controller.SetBounds(RECT { left: 0, top: 0, right, bottom }) }.context("sizing the page")
    }

    /// A page nobody sees stands still.
    fn pause(&mut self, paused: bool) {
        if paused == self.paused {
            return;
        }
        self.paused = paused;
        println!("  {}", if paused { "hidden — paused" } else { "visible — resumed" });
        self.post(&json!({ "paused": paused }));
        // Safety: as above.
        unsafe {
            let _ = self.controller.SetIsVisible(!paused);
            let _ = self.page.cast::<ICoreWebView2_8>().and_then(|page| page.SetIsMuted(paused || self.muted));
        }
    }

    /// Tell the page of the pointer, whose events on the desktop are Explorer's. It takes them as if they came from Windows.
    fn point(&mut self, (at, pressed): ((i32, i32), bool)) {
        let before = std::mem::replace(&mut self.pointer, (at, pressed));
        if before == (at, pressed) {
            return;
        }
        let Some(input) = explorer::handle(&self.window).ok().and_then(input) else { return };
        let message = match (before.1, pressed) {
            (false, true) => WM_LBUTTONDOWN,
            (true, false) => WM_LBUTTONUP,
            _ => WM_MOUSEMOVE,
        };
        let place = LPARAM(((at.1 as isize) << 16) | (at.0 as isize & 0xFFFF));
        // Safety: a window that is gone takes no message.
        let _ = unsafe { PostMessageW(Some(input), message, WPARAM(usize::from(pressed)), place) };
    }
}

impl App<'_> {
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<View> {
        let screen = event_loop.primary_monitor().or_else(|| event_loop.available_monitors().next());
        let size = self.settings.resolution.map(|size| PhysicalSize::new(size.width, size.height));
        let size = size.or_else(|| screen.as_ref().map(winit::monitor::MonitorHandle::size)).unwrap_or(PhysicalSize::new(1920, 1080));
        let title = project::display_name(self.project);
        let mut attributes = Window::default_attributes().with_title(title).with_inner_size(size);
        if self.settings.background.is_some() {
            attributes = attributes.with_decorations(false).with_visible(false);
        }
        let window = event_loop.create_window(attributes).context("opening a window")?;
        if let Some(background) = &self.settings.background {
            desktop::attach(&window, &background.name)?;
        }
        #[expect(clippy::cast_precision_loss, reason = "a refresh rate in millihertz, nowhere near 2^24")]
        let refresh = || screen.and_then(|screen| screen.refresh_rate_millihertz()).map(|rate| rate as f32 / 1000.0);
        let fps = self.settings.fps.filter(|&fps| fps > 0.0).or_else(refresh).unwrap_or(60.0);

        let data = std::env::var_os("LOCALAPPDATA").map_or_else(std::env::temp_dir, PathBuf::from).join("wallpaper-engine").join("web");
        std::fs::create_dir_all(&data).with_context(|| format!("making {}", data.display()))?;
        let controller = controller(&window, &data)?;
        // Safety: calls on the thread the browser was made on, from here to the end.
        let page = unsafe { controller.CoreWebView2() }.context("reaching the page")?;
        restrict(&page, self.settings.volume <= 0.0)?;
        listen(&controller, &page, &origin(self.project), &self.tell)?;
        let picked = Picked::new(data.with_file_name("web-files").join(origin(self.project)))?;
        let mut told = self.shown.clone();
        let folders = picked.share(&mut told);
        add_script(&page, &script(&told, (&folders, &picked_origin(self.project)), fps, self.settings.volume))?;

        let root = std::path::absolute(&self.project.root).context("finding the wallpaper's folder")?;
        let view = View { window, controller, page, paused: false, muted: self.settings.volume <= 0.0, pointer: ((-1, -1), false) };
        for (at, folder, access) in [
            (origin(self.project), root.as_path(), COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_DENY_CORS),
            (picked_origin(self.project), picked.folder.as_path(), COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_ALLOW),
        ] {
            unsafe { view.page.cast::<ICoreWebView2_3>()?.SetVirtualHostNameToFolderMapping(&HSTRING::from(at), &HSTRING::from(folder), access) }
                .context("giving the page its files")?;
        }
        self.picked = Some(picked);
        view.fill(view.window.inner_size())?;
        unsafe { view.page.Navigate(&HSTRING::from(self.address.as_str())) }.context("opening the page")?;
        Ok(view)
    }

    /// Whether to go on.
    fn heed(&mut self, said: Said) -> Result<bool> {
        match said {
            Said::Quit => return Ok(false),
            Said::Failed(why) => bail!("{why}"),
            Said::Loaded => self.loaded = Some(Instant::now()),
            Said::Page(message) => {
                let message: Value = serde_json::from_str(&message).unwrap_or_default();
                match message["wants"].as_str() {
                    Some("audio") if !self.audio => {
                        self.audio = true;
                        self.ear = Ear::open();
                    }
                    Some("media") if self.media.is_none() => self.media = Media::hear(),
                    _ => {}
                }
                if let Some(line) = message["log"].as_str().filter(|_| self.lines < MOST_LINES) {
                    self.lines += 1;
                    println!("  page: {line}");
                }
            }
        }
        Ok(true)
    }

    /// Tell the page of the settings that have changed.
    fn choose(&mut self) {
        let (Some(chosen), Some(view), Some(picked)) = (&mut self.chosen, &self.view, &self.picked) else { return };
        if self.looked.elapsed() < LOOK_EVERY {
            return;
        }
        self.looked = Instant::now();
        let values = match chosen.changed() {
            None => return,
            Some(Ok(values)) => values,
            Some(Err(error)) => return eprintln!("  {error:#}"),
        };
        let shown = settings::over(&self.project.properties, &values);
        let before = std::mem::replace(&mut self.shown, shown);
        let mut told = self.shown.clone();
        let folders = picked.share(&mut told);
        told.retain(|name, _| before.get(name) != self.shown.get(name));
        view.post(&json!({ "user": told, "folders": folders }));
    }

    /// Tell the page what it has asked to hear of, and take its picture when one is wanted.
    fn tick(&mut self) -> Result<bool> {
        while let Ok(said) = self.said.try_recv() {
            if !self.heed(said)? {
                return Ok(false);
            }
        }
        self.choose();
        let (Some(view), Some(loaded)) = (&mut self.view, self.loaded) else { return Ok(true) };
        if self.watch.is_none() {
            self.watch = Watch::new(&view.window, self.settings.background.as_ref().map(|background| background.pause), None);
        }
        if let Some(watch) = &mut self.watch {
            view.pause(watch.hidden().unwrap_or(false));
            // Not while a game runs: whoever watches over it need not wonder who asks for the mouse.
            if !view.paused
                && let Some(pointer) = watch.pointer()
            {
                view.point(pointer);
            }
        }
        let time = loaded.elapsed().as_secs_f32();
        let now = Instant::now();
        if self.audio && !view.paused && now >= self.due {
            // Late by more than a turn, it goes on from now.
            self.due = (self.due + HEARD_EVERY).max(now);
            let levels = self.ear.as_mut().map_or_else(Levels::default, |ear| {
                ear.listen(time);
                ear.levels().clone()
            });
            view.post(&json!({ "audio": levels.sides.concat() }));
        }
        if let Some(media) = &mut self.media {
            for (handler, event) in media.news(time) {
                if let Some(message) = news(handler, event, media.covers[0].as_deref().map(|cover| &cover.image)) {
                    view.post(&message);
                }
            }
        }
        let moment = std::env::var("SIMULATE_TIME").ok().and_then(|value| value.parse().ok()).unwrap_or(1.0);
        if let Some(path) = self.dump.take_if(|_| time >= moment) {
            photograph(&view.page, &path)?;
            println!("  wrote {}", path.display());
            return Ok(false);
        }
        Ok(true)
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.view.is_some() {
            return;
        }
        match self.open(event_loop) {
            Ok(view) => self.view = Some(view),
            Err(error) => {
                self.failed = Some(error);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let escape = |event: &KeyEvent| event.state == ElementState::Pressed && event.logical_key == Key::Named(NamedKey::Escape);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            // Explorer ended, and the window on its desktop with it.
            WindowEvent::Destroyed if self.settings.background.is_some() => {
                self.failed = desktop::again().err();
                event_loop.exit();
            }
            WindowEvent::KeyboardInput { event, .. } if escape(&event) => event_loop.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some(Err(error)) = self.view.as_ref().map(|view| view.fill(size)) {
                    eprintln!("  {error:#}");
                }
            }
            WindowEvent::Moved(_) => {
                if let Some(view) = &self.view {
                    // Safety: a call on the thread the browser was made on. It only places pop-ups.
                    let _ = unsafe { view.controller.NotifyParentWindowPositionChanged() };
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match self.tick() {
            Ok(true) => {}
            Ok(false) => event_loop.exit(),
            Err(error) => {
                self.failed = Some(error);
                event_loop.exit();
            }
        }
        let paused = self.view.as_ref().is_none_or(|view| view.paused);
        let next = Instant::now() + if paused || self.settings.background.is_none() { LOOK_EVERY } else { POINT_EVERY };
        event_loop.set_control_flow(ControlFlow::WaitUntil(if self.audio && !paused { self.due.min(next) } else { next }));
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(view) = self.view.take() {
            // Safety: as above. The browser writes down what pages stored.
            let _ = unsafe { view.controller.Close() };
        }
    }
}

/// The window in ours that the browser takes the mouse with.
fn input(window: HWND) -> Option<HWND> {
    unsafe extern "system" fn keep(window: HWND, found: LPARAM) -> BOOL {
        let mut name = [0; 64];
        // Safety: writes no more than the buffer holds; `found` is the option below, which outlives the enumeration.
        unsafe {
            let length = usize::try_from(GetClassNameW(window, &mut name)).unwrap_or(0);
            if String::from_utf16_lossy(&name[..length]) != "Chrome_RenderWidgetHostHWND" {
                return BOOL(1);
            }
            *(found.0 as *mut Option<HWND>) = Some(window);
        }
        BOOL(0)
    }
    let mut found = None;
    // Safety: as above.
    let _ = unsafe { EnumChildWindows(Some(window), Some(keep), LPARAM(&raw mut found as isize)) };
    found
}

fn controller(window: &Window, data: &Path) -> Result<ICoreWebView2Controller> {
    let hwnd = explorer::handle(window)?;
    let environment = runtime::environment(data)?;
    let (tell, made) = channel();
    CreateCoreWebView2ControllerCompletedHandler::wait_for_async_operation(
        // Safety: the window outlives the browser in it, which `exiting` closes first.
        Box::new(move |handler| unsafe { environment.CreateCoreWebView2Controller(hwnd, &handler) }.map_err(Into::into)),
        Box::new(move |result, controller| {
            result?;
            let _ = tell.send(controller);
            Ok(())
        }),
    )
    .map_err(|error| anyhow!("putting a browser in the window: {error}"))?;
    made.try_recv().ok().flatten().context("no browser for the window")
}

/// A page is a picture: it opens no windows, menus or dialogs, and is not asked about.
fn restrict(page: &ICoreWebView2, muted: bool) -> Result<()> {
    // Safety: calls on the thread the browser was made on.
    unsafe {
        let settings = page.Settings()?.cast::<ICoreWebView2Settings3>()?;
        settings.SetAreDefaultScriptDialogsEnabled(false)?;
        settings.SetAreDefaultContextMenusEnabled(false)?;
        settings.SetAreDevToolsEnabled(false)?;
        settings.SetIsStatusBarEnabled(false)?;
        settings.SetIsZoomControlEnabled(false)?;
        settings.SetAreHostObjectsAllowed(false)?;
        settings.SetAreBrowserAcceleratorKeysEnabled(false)?;
        page.cast::<ICoreWebView2_8>()?.SetIsMuted(muted)?;
    }
    Ok(())
}

/// Hear from the page and the browser, and refuse what a wallpaper has no business with.
fn listen(controller: &ICoreWebView2Controller, page: &ICoreWebView2, origin: &str, tell: &Teller) -> Result<()> {
    let mut token = 0;
    let home = format!("http://{origin}/");
    let (said, loaded, crashed, quit) = (tell.clone(), tell.clone(), tell.clone(), tell.clone());
    let text = |read: &dyn Fn(*mut PWSTR) -> windows::core::Result<()>| {
        let mut text = PWSTR::null();
        read(&raw mut text).map(|()| take_pwstr(text))
    };
    // Safety: calls on the thread the browser was made on, whose handlers it calls there too.
    unsafe {
        let received = WebMessageReceivedEventHandler::create(Box::new(move |_, event| {
            if let Some(event) = event {
                said.say(Said::Page(text(&|to| event.TryGetWebMessageAsString(to))?));
            }
            Ok(())
        }));
        page.add_WebMessageReceived(&received, &raw mut token)?;
        let starting = NavigationStartingEventHandler::create(Box::new(move |_, event| {
            if let Some(event) = event {
                let uri = text(&|to| event.Uri(to))?;
                event.SetCancel(!uri.starts_with(&home) && !uri.starts_with("about:"))?;
            }
            Ok(())
        }));
        page.add_NavigationStarting(&starting, &raw mut token)?;
        let completed = NavigationCompletedEventHandler::create(Box::new(move |_, event| {
            let Some(event) = event else { return Ok(()) };
            let (mut fine, mut status) = (windows::core::BOOL(0), COREWEBVIEW2_WEB_ERROR_STATUS(0));
            event.IsSuccess(&raw mut fine)?;
            event.WebErrorStatus(&raw mut status)?;
            loaded.say(if fine.as_bool() { Said::Loaded } else { Said::Failed(format!("the page did not open (WebView2 status {})", status.0)) });
            Ok(())
        }));
        page.add_NavigationCompleted(&completed, &raw mut token)?;
        let failed = ProcessFailedEventHandler::create(Box::new(move |_, _| {
            crashed.say(Said::Failed("the page's browser stopped working".to_string()));
            Ok(())
        }));
        page.add_ProcessFailed(&failed, &raw mut token)?;
        let opening = NewWindowRequestedEventHandler::create(Box::new(|_, event| event.map_or(Ok(()), |event| event.SetHandled(true))));
        page.add_NewWindowRequested(&opening, &raw mut token)?;
        let asking = |_, event: Option<_>| match event {
            Some(event) => webview2_com::Microsoft::Web::WebView2::Win32::ICoreWebView2PermissionRequestedEventArgs::SetState(&event, COREWEBVIEW2_PERMISSION_STATE_DENY),
            None => Ok(()),
        };
        page.add_PermissionRequested(&PermissionRequestedEventHandler::create(Box::new(asking)), &raw mut token)?;
        let saving = DownloadStartingEventHandler::create(Box::new(|_, event| event.map_or(Ok(()), |event| event.SetCancel(true))));
        page.cast::<ICoreWebView2_4>()?.add_DownloadStarting(&saving, &raw mut token)?;
        // The page has the keyboard, so the window does not hear of it.
        let pressed = AcceleratorKeyPressedEventHandler::create(Box::new(move |_, event| {
            let Some(event) = event else { return Ok(()) };
            let (mut kind, mut key) = (COREWEBVIEW2_KEY_EVENT_KIND_KEY_DOWN, 0);
            event.KeyEventKind(&raw mut kind)?;
            event.VirtualKey(&raw mut key)?;
            if kind == COREWEBVIEW2_KEY_EVENT_KIND_KEY_DOWN && key == u32::from(VK_ESCAPE.0) {
                quit.say(Said::Quit);
            }
            Ok(())
        }));
        controller.add_AcceleratorKeyPressed(&pressed, &raw mut token)?;
    }
    Ok(())
}

fn add_script(page: &ICoreWebView2, script: &str) -> Result<()> {
    let (page, script) = (page.clone(), HSTRING::from(script));
    AddScriptToExecuteOnDocumentCreatedCompletedHandler::wait_for_async_operation(
        // Safety: a call on the thread the browser was made on.
        Box::new(move |handler| unsafe { page.AddScriptToExecuteOnDocumentCreated(&script, &handler) }.map_err(Into::into)),
        Box::new(|result, _| result),
    )
    .map_err(|error| anyhow!("adding our script to the page: {error}"))
}

/// The page as it is, as a PNG.
fn photograph(page: &ICoreWebView2, path: &Path) -> Result<()> {
    // Safety: a call that opens a file, and one on the thread the browser was made on.
    let file = unsafe { SHCreateStreamOnFileEx(&HSTRING::from(path), (STGM_CREATE | STGM_WRITE).0, 0x80, true, None) }
        .with_context(|| format!("creating {}", path.display()))?;
    let page = page.clone();
    CapturePreviewCompletedHandler::wait_for_async_operation(
        Box::new(move |handler| unsafe { page.CapturePreview(COREWEBVIEW2_CAPTURE_PREVIEW_IMAGE_FORMAT_PNG, &file, &handler) }.map_err(Into::into)),
        Box::new(|result| result),
    )
    .map_err(|error| anyhow!("taking a picture of the page: {error}"))
}
