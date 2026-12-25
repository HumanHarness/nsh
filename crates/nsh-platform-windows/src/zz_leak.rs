//! Measurement only (never merged): what a window opened and closed keeps
//! of video and private memory, one layer at a time.
//!
//! `ZZ_MODE`: `raw` (a Win32 window and a flip swap chain on one Direct3D 11
//! device, no NSH), `dev` (a Direct3D 11 device made and let go), `nsh` (an
//! NSH window), `gpu` (an NSH window with a GPU view that draws every
//! frame). `ZZ_W`/`ZZ_H`: the window's size; `ZZ_VW`/`ZZ_VH`: the GPU
//! view's; `ZZ_ROUNDS`.
#![allow(warnings, clippy::all)]

use std::time::{Duration, Instant};

use nsh_core::{
    Command, MountItem, NodeId, Points, ROOT_ID, ViewKind,
    desktop::{DesktopCommand, OpenWindow, WindowAttributes, WindowCloseCause, WindowOptions},
    geometry::Size,
};
use nsh_gpu::{GpuFrame, GpuRenderer, wgpu};
use windows::{
    Win32::{
        Graphics::{Direct3D11::*, Dxgi::*},
        System::{ProcessStatus::*, Threading::GetCurrentProcess},
        UI::WindowsAndMessaging::*,
    },
    core::{Interface, w},
};

fn pump(ms: u64) {
    let until = Instant::now() + Duration::from_millis(ms);
    while Instant::now() < until {
        let mut msg = MSG::default();
        // SAFETY: the thread's own queue.
        unsafe {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Dedicated and shared video memory, and private bytes, in KB.
fn used(adapter: &IDXGIAdapter3) -> (u64, u64, usize) {
    // SAFETY: plain queries into locals.
    unsafe {
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local);
        let _ = adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared);
        let mut m = PROCESS_MEMORY_COUNTERS_EX::default();
        let size = std::mem::size_of_val(&m) as u32;
        let _ = GetProcessMemoryInfo(GetCurrentProcess(), &mut m as *mut _ as *mut _, size);
        (local.CurrentUsage >> 10, shared.CurrentUsage >> 10, m.PrivateUsage >> 10)
    }
}

fn number(name: &str, or: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or)
}

struct Red;
impl GpuRenderer for Red {
    fn animating(&self) -> bool {
        true
    }
    fn render(&mut self, frame: &mut GpuFrame<'_>) {
        let target = frame.target().clone();
        frame.encoder().begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::RED),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        frame.emit("drawn", true.into());
    }
}

#[test]
#[ignore = "a measurement"]
fn zz_windows() {
    let mode = std::env::var("ZZ_MODE").unwrap_or("nsh".into());
    let (w, h) = (number("ZZ_W", 1440), number("ZZ_H", 900));
    let (vw, vh) = (number("ZZ_VW", 1280), number("ZZ_VH", 720));
    // Holds the shared devices for the whole run, as the app does.
    let app = crate::app::AppView::new(None, Default::default()).unwrap();
    let surface = app.surface().clone();
    let gfx = crate::gfx::get().unwrap();
    // SAFETY: plain COM queries on the live device.
    let adapter: IDXGIAdapter3 =
        unsafe { gfx.d3d.cast::<IDXGIDevice>().unwrap().GetAdapter() }.unwrap().cast().unwrap();
    println!("mode {mode} window {w}x{h} view {vw}x{vh}");
    let mut first = None;
    for round in 0..number("ZZ_ROUNDS", 25) {
        let mut alive = String::new();
        match mode.as_str() {
            "raw" => raw(&gfx, w, h),
            "dev" => {
                drop(crate::gfx::zz_create());
                pump(200);
            }
            _ => alive = nsh(&surface, 100 + round * 10, (w, h), (mode == "gpu").then_some((vw, vh))),
        }
        pump(700);
        let u = used(&adapter);
        let f = *first.get_or_insert(u);
        println!(
            "{round:2} local {} KB ({:+}) shared {} KB private {} KB ({:+}) {alive}",
            u.0, u.0 as i64 - f.0 as i64, u.1, u.2, u.2 as i64 - f.2 as i64
        );
    }
}

fn nsh(
    surface: &std::rc::Rc<crate::surface::Surface>,
    id: NodeId,
    size: (u32, u32),
    gpu: Option<(u32, u32)>,
) -> String {
    let mut open = OpenWindow::default();
    open.options = WindowOptions::new(format!("probe-{id}"));
    open.options.attributes = WindowAttributes::for_kind(open.options.kind);
    open.options.default_size = Some(Size::new(Points(size.0 as f32), Points(size.1 as f32)));
    let mut items = vec![
        MountItem::Create { id, kind: ViewKind::Modal },
        MountItem::Insert { parent: ROOT_ID, child: id, before: None },
        MountItem::Command {
            id,
            command: Command::Desktop(Box::new(DesktopCommand::OpenWindow(Box::new(open)))),
        },
    ];
    let child = id + 1;
    if let Some((w, h)) = gpu {
        items.extend([
            MountItem::Create { id: child, kind: ViewKind::View },
            MountItem::Insert { parent: id, child, before: None },
            MountItem::Frame { id: child, frame: crate::geom::rect(0.0, 0.0, w as f32, h as f32) },
            MountItem::GpuView { id: child, source: Some(nsh_gpu::renderer_source(|| Red)) },
        ]);
    }
    let apply = |items: &[MountItem]| {
        let mut m = surface.mounter.borrow_mut();
        for item in items {
            m.apply(surface, item);
        }
        m.end_batch(surface);
    };
    surface.record_events();
    apply(&items);
    pump(2000);
    let drawn = surface.take_events().iter().filter(|e| e.1 == nsh_core::EventKind::NativeEvent).count();
    let window = crate::app_window::zz_window(surface, id);
    let root = surface.view(id).unwrap().downgrade();
    let view = surface.view(child).map(|v| v.downgrade());
    crate::app_window::closed(surface, id, WindowCloseCause::ClosePress);
    pump(200);
    if gpu.is_some() {
        apply(&[MountItem::Remove { id: child }, MountItem::Delete { id: child }]);
    }
    apply(&[MountItem::Remove { id }, MountItem::Delete { id }]);
    pump(100);
    format!(
        "drawn {drawn}; still held: window {} root {} view {}",
        window.strong_count(),
        root.upgrade().is_some(),
        view.is_some_and(|v| v.upgrade().is_some())
    )
}

fn raw(gfx: &crate::gfx::Gfx, w: u32, h: u32) {
    use windows::Win32::Graphics::Dxgi::Common::*;
    // SAFETY: plain Win32 and COM calls on objects made here.
    unsafe {
        let hwnd = CreateWindowExW(
            Default::default(), w!("STATIC"), w!("probe"), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT, CW_USEDEFAULT, w as i32, h as i32, None, None, None, None,
        )
        .unwrap();
        let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: w,
            Height: h,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: DXGI_SCALING_NONE,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
            ..Default::default()
        };
        let swap = factory.CreateSwapChainForHwnd(&gfx.d3d, hwnd, &desc, None, None).unwrap();
        let cx = gfx.d3d.GetImmediateContext().unwrap();
        for i in 0..60 {
            let back: ID3D11Texture2D = swap.GetBuffer(0).unwrap();
            let mut target = None;
            gfx.d3d.CreateRenderTargetView(&back, None, Some(&mut target)).unwrap();
            cx.ClearRenderTargetView(target.as_ref().unwrap(), &[i as f32 / 60.0, 0.2, 0.4, 1.0]);
            let _ = swap.Present(1, DXGI_PRESENT(0));
            pump(1);
        }
        let _ = ShowWindow(hwnd, SW_HIDE);
        pump(200);
        cx.ClearState();
        drop(swap);
        cx.Flush();
        let _ = DestroyWindow(hwnd);
    }
}
