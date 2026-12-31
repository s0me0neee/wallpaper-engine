//! Starting `WebView2` without `WebView2Loader.dll`.
//!
//! For the GNU toolchain that loader is a DLL that would have to lie beside our executable, or not even a scene would start.
//! All it does is find the installed browser and call this one function in it, which programs with an older loader built in
//! call too, so it cannot change under us.

use anyhow::{Context, Result, anyhow};
use std::path::{Path, PathBuf};
use webview2_com::Microsoft::Web::WebView2::Win32::{
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler, ICoreWebView2Environment, ICoreWebView2EnvironmentOptions,
};
use webview2_com::{CoreWebView2EnvironmentOptions, CreateCoreWebView2EnvironmentCompletedHandler};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
use windows::Win32::System::Registry::{HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
use windows::core::{HRESULT, HSTRING, Interface, PCWSTR, s, w};

/// `(whether a running browser will do, 0 for the installed one, its data folder, options, handler)`.
type Create = unsafe extern "system" fn(bool, i32, PCWSTR, *mut core::ffi::c_void, *mut core::ffi::c_void) -> HRESULT;

/// Videos and music start without a click, as in WE.
const ARGUMENTS: &str = "--autoplay-policy=no-user-gesture-required";

/// A browser that keeps what pages store in `data`.
pub fn environment(data: &Path) -> Result<ICoreWebView2Environment> {
    let library = library().context("Microsoft Edge WebView2 is not installed (https://developer.microsoft.com/microsoft-edge/webview2)")?;
    // Safety: the browser's own library, which stays loaded, and the signature its loader calls it by.
    let create: Create = unsafe {
        let module = LoadLibraryExW(&HSTRING::from(library.as_path()), None, LOAD_WITH_ALTERED_SEARCH_PATH)
            .with_context(|| format!("loading {}", library.display()))?;
        let create = GetProcAddress(module, s!("CreateWebViewEnvironmentWithOptionsInternal")).context("this WebView2 has no way in")?;
        std::mem::transmute::<unsafe extern "system" fn() -> isize, Create>(create)
    };
    let options = CoreWebView2EnvironmentOptions::default();
    // Safety: nothing else holds the options yet.
    unsafe { options.set_additional_browser_arguments(ARGUMENTS.to_string()) };
    let options: ICoreWebView2EnvironmentOptions = options.into();
    let data = HSTRING::from(data);
    let (tell, made) = std::sync::mpsc::channel();
    let start = move |handler: ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler| {
        // Safety: all four pointers live through the call, and the browser holds on to those it keeps.
        unsafe { create(true, 0, PCWSTR(data.as_ptr()), options.as_raw(), handler.as_raw()) }.ok().map_err(Into::into)
    };
    let done = move |result: windows::core::Result<()>, environment| {
        result?;
        let _ = tell.send(environment);
        Ok(())
    };
    CreateCoreWebView2EnvironmentCompletedHandler::wait_for_async_operation(Box::new(start), Box::new(done))
        .map_err(|error| anyhow!("starting WebView2: {error}"))?;
    made.try_recv().ok().flatten().context("WebView2 did not start")
}

/// The library of the installed browser, which its updater writes down.
fn library() -> Option<PathBuf> {
    const CLIENT: PCWSTR = w!(r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\ClientState\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}");
    const OWN: PCWSTR = w!(r"SOFTWARE\Microsoft\EdgeUpdate\ClientState\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}");
    let kind = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        "x86" => "x86",
        _ => "x64",
    };
    [(HKEY_LOCAL_MACHINE, CLIENT), (HKEY_LOCAL_MACHINE, OWN), (HKEY_CURRENT_USER, OWN)]
        .into_iter()
        .filter_map(|(root, key)| folder(root, key))
        .map(|folder| folder.join("EBWebView").join(kind).join("EmbeddedBrowserWebView.dll"))
        .find(|path| path.is_file())
}

fn folder(root: HKEY, key: PCWSTR) -> Option<PathBuf> {
    let mut text = [0_u16; 1024];
    let mut size = u32::try_from(size_of_val(&text)).ok()?;
    // Safety: `size` is the room in `text`.
    unsafe { RegGetValueW(root, key, w!("EBWebView"), RRF_RT_REG_SZ, None, Some(text.as_mut_ptr().cast()), Some(&raw mut size)) }.ok().ok()?;
    let end = text.iter().position(|&unit| unit == 0)?;
    Some(PathBuf::from(String::from_utf16_lossy(&text[..end])))
}
