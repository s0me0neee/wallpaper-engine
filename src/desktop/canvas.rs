//! How frames drawn with OpenGL get onto the desktop.
//!
//! Between the icons and the picture Windows shows nothing that a graphics driver puts into a window by itself: `SwapBuffers`
//! succeeds there and the window stays empty (plan.md §4.54). What the compositor is handed it does show. So a frame is drawn
//! into a Direct3D texture that OpenGL shares (`WGL_NV_DX_interop2`), copied into a swap chain, and that is the window's content.

use anyhow::{Context, Result, anyhow, ensure};
use glow::HasContext as _;
use std::ffi::{CStr, c_void};
use std::sync::Arc;
use windows::Win32::Foundation::{HANDLE, HMODULE, HWND};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
};
use windows::Win32::Graphics::DirectComposition::{DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget, IDCompositionVisual};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_PRESENT, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter1, IDXGIDevice, IDXGIFactory2, IDXGISwapChain1,
};
use windows::core::Interface;

const WRITE_DISCARD: u32 = 2;

/// `WGL_NV_DX_interop2`, by the names it has there.
#[derive(Clone, Copy)]
struct Interop {
    open: unsafe extern "system" fn(*mut c_void) -> HANDLE,
    close: unsafe extern "system" fn(HANDLE) -> i32,
    register: unsafe extern "system" fn(HANDLE, *mut c_void, u32, u32, u32) -> HANDLE,
    unregister: unsafe extern "system" fn(HANDLE, HANDLE) -> i32,
    lock: unsafe extern "system" fn(HANDLE, i32, *mut HANDLE) -> i32,
    unlock: unsafe extern "system" fn(HANDLE, i32, *mut HANDLE) -> i32,
}

impl Interop {
    fn load(find: &dyn Fn(&CStr) -> *const c_void) -> Option<Self> {
        let find = |name| Some(find(name)).filter(|found| !found.is_null());
        // Safety: the types are the extension's own for these names.
        unsafe {
            Some(Interop {
                open: std::mem::transmute::<*const c_void, unsafe extern "system" fn(*mut c_void) -> HANDLE>(find(c"wglDXOpenDeviceNV")?),
                close: std::mem::transmute::<*const c_void, unsafe extern "system" fn(HANDLE) -> i32>(find(c"wglDXCloseDeviceNV")?),
                register: std::mem::transmute::<*const c_void, unsafe extern "system" fn(HANDLE, *mut c_void, u32, u32, u32) -> HANDLE>(
                    find(c"wglDXRegisterObjectNV")?,
                ),
                unregister: std::mem::transmute::<*const c_void, unsafe extern "system" fn(HANDLE, HANDLE) -> i32>(find(c"wglDXUnregisterObjectNV")?),
                lock: std::mem::transmute::<*const c_void, unsafe extern "system" fn(HANDLE, i32, *mut HANDLE) -> i32>(find(c"wglDXLockObjectsNV")?),
                unlock: std::mem::transmute::<*const c_void, unsafe extern "system" fn(HANDLE, i32, *mut HANDLE) -> i32>(find(c"wglDXUnlockObjectsNV")?),
            })
        }
    }
}

/// What the compositor shows in the wallpaper's window.
pub struct Canvas {
    gl: Arc<glow::Context>,
    interop: Interop,
    /// Direct3D as OpenGL knows it.
    shared: HANDLE,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    chain: IDXGISwapChain1,
    drawing: Drawing,
    /// Whether to wait for the display.
    paced: bool,
    /// They hold the picture up for as long as they live.
    _composition: (IDCompositionDevice, IDCompositionTarget, IDCompositionVisual),
}

/// The texture a frame is drawn into, which both sides have.
struct Drawing {
    texture: ID3D11Texture2D,
    object: HANDLE,
    name: glow::Texture,
    framebuffer: glow::Framebuffer,
    size: (u32, u32),
}

impl Canvas {
    /// One that fills `window`, of `size`. `find` looks up OpenGL's functions, whose context is current.
    pub fn open(window: HWND, gl: &Arc<glow::Context>, find: &dyn Fn(&CStr) -> *const c_void, size: (u32, u32), paced: bool) -> Result<Self> {
        let interop = Interop::load(find).context("the graphics driver cannot share pictures between OpenGL and Direct3D (WGL_NV_DX_interop2)")?;
        // Safety: from here on, calls on objects that are held for as long as they are used, on the one thread.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory1().context("reaching DXGI")?;
            // The one OpenGL draws with is the one that can be shared with; the driver refuses the others.
            let found = (0..).map_while(|index| factory.EnumAdapters1(index).ok()).find_map(|adapter| {
                let (device, context) = direct3d(&adapter).ok()?;
                let shared = (interop.open)(device.as_raw());
                if shared.is_invalid() {
                    return None;
                }
                let drawing = drawing(gl, interop, shared, &device, size);
                if drawing.is_err() {
                    (interop.close)(shared);
                }
                Some((device, context, shared, drawing.ok()?))
            });
            let (device, context, shared, drawing) = found.context("no Direct3D device shares pictures with OpenGL's")?;

            let description = DXGI_SWAP_CHAIN_DESC1 {
                Width: size.0,
                Height: size.1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                ..Default::default()
            };
            let chain = factory.CreateSwapChainForComposition(&device, &raw const description, None).context("making the desktop's swap chain")?;
            let composer: IDCompositionDevice = DCompositionCreateDevice(&device.cast::<IDXGIDevice>()?).context("reaching the compositor")?;
            let target = composer.CreateTargetForHwnd(window, true).context("composing the wallpaper's window")?;
            let visual = composer.CreateVisual()?;
            visual.SetContent(&chain)?;
            target.SetRoot(&visual)?;
            composer.Commit().context("composing the wallpaper's window")?;
            Ok(Canvas { gl: Arc::clone(gl), interop, shared, device, context, chain, drawing, paced, _composition: (composer, target, visual) })
        }
    }

    /// Let `draw` draw a frame, top row first, and show it.
    pub fn show(&mut self, draw: impl FnOnce(glow::Framebuffer)) -> Result<()> {
        let mut object = self.drawing.object;
        // Safety: as in `open`. Between `lock` and `unlock` the texture is OpenGL's, and otherwise Direct3D's.
        unsafe {
            ensure!((self.interop.lock)(self.shared, 1, &raw mut object) != 0, "the desktop's picture could not be drawn on");
            draw(self.drawing.framebuffer);
            ensure!((self.interop.unlock)(self.shared, 1, &raw mut object) != 0, "the desktop's picture could not be handed over");
            let buffer: ID3D11Texture2D = self.chain.GetBuffer(0)?;
            self.context.CopyResource(&buffer, &self.drawing.texture);
            self.chain.Present(u32::from(self.paced), DXGI_PRESENT(0)).ok().context("showing the desktop's picture")
        }
    }

    pub fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        if size == self.drawing.size {
            return Ok(());
        }
        // Safety: as in `open`.
        unsafe {
            let new = drawing(&self.gl, self.interop, self.shared, &self.device, size)?;
            let old = std::mem::replace(&mut self.drawing, new);
            self.forget(&old)?;
            self.chain
                .ResizeBuffers(0, size.0, size.1, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SWAP_CHAIN_FLAG(0))
                .context("resizing the desktop's picture")
        }
    }

    unsafe fn forget(&self, old: &Drawing) -> Result<()> {
        let released = unsafe { (self.interop.unregister)(self.shared, old.object) };
        unsafe {
            self.gl.delete_framebuffer(old.framebuffer);
            self.gl.delete_texture(old.name);
        }
        ensure!(released != 0, "the desktop's picture could not be given up");
        Ok(())
    }
}

unsafe fn direct3d(adapter: &IDXGIAdapter1) -> Result<(ID3D11Device, ID3D11DeviceContext)> {
    let (mut device, mut context) = (None, None);
    unsafe {
        D3D11CreateDevice(
            adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&raw mut device),
            None,
            Some(&raw mut context),
        )?;
    }
    device.zip(context).context("no Direct3D device")
}

unsafe fn drawing(gl: &glow::Context, interop: Interop, shared: HANDLE, device: &ID3D11Device, size: (u32, u32)) -> Result<Drawing> {
    let description = D3D11_TEXTURE2D_DESC {
        Width: size.0,
        Height: size.1,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: u32::try_from(D3D11_BIND_RENDER_TARGET.0)?,
        ..Default::default()
    };
    let mut texture = None;
    unsafe {
        device.CreateTexture2D(&raw const description, None, Some(&raw mut texture))?;
        let texture = texture.context("no texture")?;
        let name = gl.create_texture().map_err(|error| anyhow!(error))?;
        let mut object = (interop.register)(shared, texture.as_raw(), name.0.get(), glow::TEXTURE_2D, WRITE_DISCARD);
        ensure!(!object.is_invalid(), "the texture is not shared");
        ensure!((interop.lock)(shared, 1, &raw mut object) != 0, "the texture is not OpenGL's");
        let framebuffer = gl.create_framebuffer().map_err(|error| anyhow!(error))?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(name), 0);
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        (interop.unlock)(shared, 1, &raw mut object);
        ensure!(status == glow::FRAMEBUFFER_COMPLETE, "the shared texture cannot be drawn into ({status:#x})");
        Ok(Drawing { texture, object, name, framebuffer, size })
    }
}
