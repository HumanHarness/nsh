//! GPU views: views whose box a renderer of the app's own draws with wgpu
//! ([`nsh_core::gpu`], `MountItem::GpuView`), on the surface's render
//! thread (`nsh_engine::gpu`), drawn as a Direct2D bitmap under the
//! children.
//!
//! The surface keeps one [`GpuViews`] (made with the first GPU view, which
//! starts the render thread and opens its device there: the UI thread never
//! waits for it). Its frames go to textures shared with the window's
//! Direct3D 11 device ([`GpuViews::show_on_surfaces`]) where the render
//! device is Direct3D 12's: each new frame's texture is opened on the
//! window's device and drawn as it is, no pixel leaving the GPU, as a
//! shader's are ([`crate::shader::open`]; the fence is signalled once the
//! frame that drew it is submitted, [`crate::shader::signal_drawn`]). A
//! texture that cannot be opened (another adapter, a driver without shared
//! fences) sends the view back to reading its frames back ([`reveal`]),
//! copied into a bitmap ([`crate::shader::upload`]). Bitmaps are made again
//! after a device loss of the window's device.
//!
//! While any view wants a frame, a client of the surface's frame ticker
//! ([`Surface::on_frame_at`]) asks for the frames due on every frame, at each
//! view's size and the surface's scale, collects those done and draws their
//! views again. The frame is drawn over the view's background, under its
//! content and children, clipped to its rounded box as a shader's fill is
//! ([`draw`]). A view out of sight (hidden, concealed, detached, its window
//! hidden or minimized) renders nothing until a frame of its window finds it
//! in sight again ([`reveal`]). The render thread wakes the window when it
//! has something for it ([`ready`]); the renderers' events reach the app as
//! the views' `NativeEvent`s.

use std::{
    cell::RefCell,
    rc::{Rc, Weak},
    sync::Arc,
};

use nsh_core::{
    EventKind, EventPayload, JsonValue, NodeId, animation::AnimatedPropValue, gpu::GpuSource,
};
use nsh_engine::{gpu::GpuViews, shader::PixelFormat};
use windows::Win32::Graphics::Direct2D::{ID2D1Bitmap1, ID2D1DeviceContext};

use crate::{
    render::DrawCx,
    shader::{Drawn, Opened},
    surface::{Next, Surface},
    view::{NshView, ViewState},
};

/// What a GPU view shows.
#[derive(Default)]
pub(crate) struct GpuState {
    /// The surface whose views render it.
    surface: Weak<Surface>,
    /// The bitmap of the last frame read back (made while drawing, which
    /// only sees the state).
    drawn: RefCell<Option<Drawn>>,
    /// Its shared textures opened on the window's device, while its frames
    /// go to them.
    opened: RefCell<Option<Opened>>,
}

/// The surface's GPU views, and whether its frame client runs.
#[derive(Default)]
pub(crate) struct SurfaceGpu {
    views: Option<GpuViews>,
    /// The GPU views, to size them and tell those out of sight.
    shown: Vec<NshView>,
    /// Its frame client runs.
    ticking: bool,
    /// Counts the frame clients started: one of an earlier run (the app
    /// stopped meanwhile) stops.
    tick_gen: u64,
}

impl SurfaceGpu {
    fn views(&mut self, surface: &Surface) -> &mut GpuViews {
        self.views.get_or_insert_with(|| {
            // BGRA, as the shaders' frames and Direct2D's bitmaps.
            let views = GpuViews::new(PixelFormat::Bgra);
            // Events (and frames) the render thread finishes after the
            // ticker stopped are collected when the window wakes.
            views.on_ready(surface.gpu_waker());
            views
        })
    }
}

thread_local! {
    /// Surfaces with GPU views out of sight ([`reveal`]).
    static HIDDEN: RefCell<Vec<Weak<Surface>>> = RefCell::default();
    /// GPU views whose shared texture could not be opened: they read their
    /// frames back from the next frame of their window ([`reveal`]).
    static UNSHARED: RefCell<Vec<(Weak<Surface>, NodeId)>> = RefCell::default();
}

/// Mounts `source`'s renderer on `view` (`None`: it draws nothing of its
/// own).
pub(crate) fn set(surface: &Rc<Surface>, view: &NshView, source: Option<GpuSource>) {
    let new = {
        let mut state = view.state_mut();
        let new = state.gpu.is_none();
        let gpu = state.gpu.get_or_insert_with(Default::default);
        gpu.surface = Rc::downgrade(surface);
        if source.is_none() {
            *gpu.drawn.get_mut() = None;
            *gpu.opened.get_mut() = None;
        }
        new
    };
    {
        let mut gpu = surface.gpu.borrow_mut();
        if !gpu.shown.contains(view) {
            gpu.shown.push(view.clone());
        }
        let views = gpu.views(surface);
        views.set(view.id(), source);
        // A view sent back to reading its frames back stays so: its
        // textures would fail to open again.
        if new {
            views.show_on_surfaces(view.id(), true);
        }
    }
    view.redraw();
    start(surface);
}

/// Whether view `id` is a GPU view.
pub(crate) fn has(surface: &Surface, id: NodeId) -> bool {
    surface
        .gpu
        .borrow()
        .views
        .as_ref()
        .is_some_and(|v| v.has(id))
}

/// Props of `view`'s renderer changed; `false` when it is no GPU view.
pub(crate) fn props(
    surface: &Rc<Surface>,
    view: &NshView,
    props: &[(Arc<str>, Option<JsonValue>)],
) -> bool {
    if view.state().gpu.is_none() {
        return false;
    }
    surface
        .gpu
        .borrow_mut()
        .views(surface)
        .set_props(view.id(), props);
    start(surface);
    true
}

/// Takes the bound props that moved for GPU views out of `moved` and
/// hands them to their renderers (the animator's `write_components`).
pub(crate) fn animated(surface: &Surface, moved: &mut Vec<(NodeId, Arc<str>, AnimatedPropValue)>) {
    let any = {
        let mut gpu = surface.gpu.borrow_mut();
        let Some(views) = gpu.views.as_mut() else {
            return;
        };
        let before = moved.len();
        moved.retain(|(id, name, value)| {
            if !views.has(*id) {
                return true;
            }
            views.set_animated(*id, name, *value);
            false
        });
        moved.len() != before
    };
    if any && let Some(surface) = Surface::by_key(surface.key()) {
        start(&surface);
    }
}

/// Its size changed: a frame of the new size is rendered.
pub(crate) fn resized(surface: &Rc<Surface>, view: &NshView) {
    if view.state().gpu.is_some() {
        start(surface);
    }
}

/// `view` was deleted: its renderer goes.
pub(crate) fn deleted(surface: &Surface, view: &NshView) {
    if view.state().gpu.is_none() {
        return;
    }
    let mut gpu = surface.gpu.borrow_mut();
    gpu.shown.retain(|v| v != view);
    if let Some(views) = gpu.views.as_mut() {
        views.remove(view.id());
    }
}

/// The app stopped: its views render no more (the render thread ends with
/// them) and the frame client stops.
pub(crate) fn clear(surface: &Surface) {
    let views = {
        let mut gpu = surface.gpu.borrow_mut();
        gpu.shown.clear();
        gpu.ticking = false;
        gpu.tick_gen += 1;
        gpu.views.take()
    };
    // Joins the render thread (at most a frame's encoding), no borrow held.
    // Without the `gpu` feature `GpuViews` is a stub with nothing to drop.
    #[allow(clippy::drop_non_drop)]
    drop(views);
}

/// The render thread has something for the window ([`GpuViews::on_ready`]):
/// the events it emitted reach the app, and the frame client runs if a
/// frame is to be collected.
pub(crate) fn ready(surface: &Rc<Surface>) {
    let events = match surface.gpu.try_borrow_mut() {
        Ok(mut gpu) => gpu.views.as_mut().map(GpuViews::take_events),
        // The frame client holds it: it takes the events itself.
        Err(_) => return,
    };
    send_events(surface, events.unwrap_or_default());
    start(surface);
}

fn send_events(surface: &Surface, events: Vec<(NodeId, Arc<str>, JsonValue)>) {
    for (id, name, data) in events {
        surface.event(
            id,
            EventKind::NativeEvent,
            EventPayload::Native { name, data },
        );
    }
}

/// Sizes the views and, with `sight`, tells those out of sight (found
/// again by [`reveal`]); `true` when one wants a frame. Sight is decided on
/// the ticker's frames, as shaders do: while a batch mounts, a view not yet
/// inserted would look out of sight.
fn sync(surface: &Rc<Surface>, sight: bool) -> bool {
    let scale = surface.scale();
    let mut hidden = false;
    let wants = {
        let mut gpu = surface.gpu.borrow_mut();
        let SurfaceGpu { views, shown, .. } = &mut *gpu;
        let Some(views) = views.as_mut() else {
            return false;
        };
        for view in shown.iter() {
            // A nested message loop (the render thread's wake) can run while
            // an outer call holds a view's state: it is sized next time, and
            // one that may be out of sight is looked for again ([`reveal`]).
            let Some((id, size)) = view.try_state().map(|s| (s.id, s.frame.size)) else {
                hidden |= sight;
                continue;
            };
            views.set_size(id, size, scale);
            if sight {
                let out = !crate::shader::in_sight_on(surface, view);
                views.set_hidden(id, out);
                hidden |= out;
            }
        }
        views.wants_frame()
    };
    if hidden {
        HIDDEN.with(|h| {
            let mut h = h.borrow_mut();
            let weak = Rc::downgrade(surface);
            if !h.iter().any(|w| w.ptr_eq(&weak)) {
                h.push(weak);
            }
        });
    }
    wants
}

/// Starts the frame client while a view wants a frame.
fn start(surface: &Rc<Surface>) {
    if surface.gpu.borrow().ticking || !sync(surface, false) {
        return;
    }
    let tick_gen = {
        let mut gpu = surface.gpu.borrow_mut();
        gpu.ticking = true;
        gpu.tick_gen
    };
    // Drawing only: no deadline keeps it running while no frames are drawn.
    surface.on_frame_at(None, move |surface, _| {
        if surface.gpu.borrow().tick_gen != tick_gen {
            return Next::Done;
        }
        if frame(surface) {
            Next::Frame
        } else {
            surface.gpu.borrow_mut().ticking = false;
            Next::Done
        }
    });
}

/// One frame of the clock: asks for the frames due, draws again the views
/// whose frame is new, reports the events; whether to tick again.
fn frame(surface: &Rc<Surface>) -> bool {
    sync(surface, true);
    let mut new = Vec::new();
    let (redrawn, events) = {
        let mut gpu = surface.gpu.borrow_mut();
        let SurfaceGpu { views, shown, .. } = &mut *gpu;
        let Some(views) = views.as_mut() else {
            return false;
        };
        // The frames shown now reach the screen at the compositor's next
        // frame: what the frames asked are told (`GpuFrame::shown_at`).
        if let Some((shown, period)) = display_target() {
            views.set_display(shown, period);
        }
        views.tick(|id| new.push(id));
        let drawn: Vec<NshView> = (shown.iter())
            .filter(|v| new.contains(&v.id()))
            .cloned()
            .collect();
        (drawn, views.take_events())
    };
    // Its own frame: no change of its children (a shader picturing views
    // around it takes them again).
    for view in redrawn {
        view.redraw();
    }
    send_events(surface, events);
    surface
        .gpu
        .borrow()
        .views
        .as_ref()
        .is_some_and(GpuViews::wants_frame)
}

/// When what a frame of the ticker draws reaches the screen, on
/// [`std::time::Instant`]'s clock, and the compositor's refresh period, from
/// the compositor's timing (`DwmGetCompositionTimingInfo`): the window's
/// flip-model swap chain presents at the next vertical blank after now
/// (`Present(1)`), and the compositor shows what it took then one refresh
/// later. `None` while nothing composes.
fn display_target() -> Option<(std::time::Instant, std::time::Duration)> {
    use std::time::{Duration, Instant};

    use windows::Win32::{
        Graphics::Dwm::{DWM_TIMING_INFO, DwmGetCompositionTimingInfo},
        System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency},
    };
    let mut info = DWM_TIMING_INFO {
        cbSize: std::mem::size_of::<DWM_TIMING_INFO>() as u32,
        ..Default::default()
    };
    // SAFETY: a plain query into a buffer of the size `cbSize` names.
    unsafe { DwmGetCompositionTimingInfo(Default::default(), &mut info) }.ok()?;
    let (mut now, mut frequency) = (0i64, 0i64);
    // SAFETY: local out values.
    unsafe {
        QueryPerformanceCounter(&mut now).ok()?;
        QueryPerformanceFrequency(&mut frequency).ok()?;
    }
    let period = info.qpcRefreshPeriod as i64;
    if period <= 0 || frequency <= 0 || info.qpcVBlank == 0 {
        return None;
    }
    let vblank = info.qpcVBlank as i64;
    // The next vertical blank after now, then the compositor's refresh.
    let next = vblank + ((now - vblank).div_euclid(period) + 1) * period;
    let shown = next + period;
    let secs = |qpc: i64| qpc as f64 / frequency as f64;
    let at = Instant::now() + Duration::from_secs_f64(secs(shown - now).max(0.0));
    Some((at, Duration::from_secs_f64(secs(period))))
}

/// Before every frame of a window: sends the views whose shared texture
/// could not be opened back to reading their frames back, and starts the
/// views that came into sight.
pub(crate) fn reveal() {
    for (surface, id) in UNSHARED.with(|u| std::mem::take(&mut *u.borrow_mut())) {
        let Some(surface) = surface.upgrade() else {
            continue;
        };
        let Ok(mut gpu) = surface.gpu.try_borrow_mut() else {
            UNSHARED.with(|u| u.borrow_mut().push((Rc::downgrade(&surface), id)));
            continue;
        };
        if let Some(views) = gpu.views.as_mut() {
            views.show_on_surfaces(id, false);
        }
        drop(gpu);
        if let Some(view) = surface.view(id)
            && let Some(mut state) = view.try_state_mut()
            && let Some(gpu) = state.gpu.as_mut()
        {
            *gpu.opened.get_mut() = None;
        }
        start(&surface);
    }
    if HIDDEN.with(|h| h.borrow().is_empty()) {
        return;
    }
    for surface in HIDDEN.with(|h| std::mem::take(&mut *h.borrow_mut())) {
        let Some(surface) = surface.upgrade() else {
            continue;
        };
        if surface.gpu.try_borrow_mut().is_err() {
            HIDDEN.with(|h| h.borrow_mut().push(Rc::downgrade(&surface)));
            continue;
        }
        // Lists the surface again while a view is still out of sight.
        sync(&surface, true);
        start(&surface);
    }
}

impl GpuState {
    /// The bitmap of view `id`'s last frame on `dc`'s device. A shared
    /// texture that cannot be opened sends the view back to reading its
    /// frames back.
    fn bitmap(&self, dc: &ID2D1DeviceContext, id: NodeId) -> Option<ID2D1Bitmap1> {
        let surface = self.surface.upgrade()?;
        let gpu = surface.gpu.try_borrow().ok()?;
        let views = gpu.views.as_ref()?;
        // Each call is a draw: the fence value it takes is signalled once
        // this frame is submitted.
        if let Some(shared) = views.surface(id) {
            match crate::shader::open(dc, &mut self.opened.borrow_mut(), &shared) {
                Ok(bitmap) => return Some(bitmap),
                Err(e) => {
                    log::debug!("GPU view: cannot open a shared frame ({e}); reading frames back");
                    UNSHARED.with(|u| u.borrow_mut().push((self.surface.clone(), id)));
                    // The switch happens before the next frame: ask for it.
                    surface.invalidate();
                    return None;
                }
            }
        }
        // Read back: the textures opened go.
        *self.opened.borrow_mut() = None;
        views
            .with_frame(id, |f| {
                crate::shader::upload(
                    dc,
                    &mut self.drawn.borrow_mut(),
                    &f.pixels,
                    (f.width, f.height),
                    f.stride,
                    f.serial,
                )
            })
            .flatten()
    }
}

/// Draws a GPU view's last frame over its box, inside its rounded corners
/// (over its background, under its content and children).
pub(crate) fn draw(cx: &mut DrawCx<'_>, state: &ViewState) {
    let Some(gpu) = state.gpu.as_deref() else {
        return;
    };
    let (w, h) = (state.frame.size.width.0, state.frame.size.height.0);
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let Some(bitmap) = gpu.bitmap(cx.dc, state.id) else {
        return;
    };
    cx.push_clip_rounded_shapes(crate::geom::rect(0.0, 0.0, w, h), state.radii());
    crate::shader::draw_bitmap(cx, &bitmap, state.frame.size, 0.0);
    cx.pop();
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use nsh_core::{MountItem, ROOT_ID, ViewKind};
    use nsh_gpu::{GpuFrame, GpuRenderer, wgpu};

    use super::*;

    /// Clears its frame to opaque red and says so.
    struct Red;

    impl GpuRenderer for Red {
        fn render(&mut self, frame: &mut GpuFrame<'_>) {
            let target = frame.target().clone();
            frame
                .encoder()
                .begin_render_pass(&wgpu::RenderPassDescriptor {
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
            frame.emit("drawn", JsonValue::from(true));
        }
    }

    fn apply(surface: &Rc<Surface>, items: &[MountItem]) {
        for item in items {
            surface.mounter.borrow_mut().apply(surface, item);
        }
    }

    /// The BGRA pixel at `(x, y)` of the surface drawn offscreen.
    fn pixel(surface: &Rc<Surface>, (x, y): (u32, u32)) -> [u8; 4] {
        let pixels = crate::render::snapshot(surface, 1.0, None).expect("a snapshot");
        let at = ((y * pixels.width + x) * 4) as usize;
        pixels.data[at..at + 4].try_into().expect("a pixel")
    }

    /// A GPU view's frame is drawn in its box (on a shared texture where
    /// the devices share one, else read back), inside its rounded corners;
    /// its renderer's events reach the app. Skipped where no GPU answers.
    #[test]
    fn a_gpu_view_shows_its_renderers_frame() {
        if crate::gfx::get().is_err() {
            // No Direct3D device, not even WARP.
            return;
        }
        let surface = Surface::new(Default::default());
        // The shaders open a device as GPU views do: without one, GPU views
        // draw nothing of their own.
        if !surface.wait_for_shader_renderer() {
            eprintln!("gpu_view: no GPU, skipped");
            return;
        }
        surface.resized((80, 60), 1.0);
        surface.record_events();
        let id: NodeId = 2;
        apply(
            &surface,
            &[
                MountItem::Create {
                    id,
                    kind: ViewKind::View,
                },
                MountItem::Insert {
                    parent: ROOT_ID,
                    child: id,
                    before: None,
                },
                MountItem::Frame {
                    id,
                    frame: crate::geom::rect(10.0, 10.0, 40.0, 30.0),
                },
                MountItem::GpuView {
                    id,
                    source: Some(nsh_gpu::renderer_source(|| Red)),
                },
            ],
        );
        let view = surface.view(id).expect("the view");
        view.state_mut().style.border_radius = nsh_core::Points(8.0);
        assert!(has(&surface, id));
        let red = [0, 0, 255, 255];
        let drawn = |events: &[(NodeId, EventKind, EventPayload)]| {
            events.iter().any(|(event_id, kind, payload)| {
                *event_id == id
                    && *kind == EventKind::NativeEvent
                    && matches!(payload, EventPayload::Native { name, .. } if &**name == "drawn")
            })
        };
        let start = Instant::now();
        let mut t = 1.0;
        let mut emitted = false;
        let center = loop {
            reveal();
            surface.step_frame_clients_at(t);
            t += 1.0 / 60.0;
            // Its events: those the ticker took, or the render thread's
            // wake's (no message loop runs here).
            ready(&surface);
            emitted |= drawn(&surface.take_events());
            let center = pixel(&surface, (30, 25));
            if (center == red && emitted) || start.elapsed() > Duration::from_secs(10) {
                break center;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(center, red, "the renderer's red frame shows");
        assert!(emitted, "the renderer's event reaches the app");
        assert_ne!(
            pixel(&surface, (10, 10)),
            red,
            "clipped to the view's rounded corners"
        );
        assert_ne!(pixel(&surface, (60, 25)), red, "nothing outside its box");

        // Hidden, and looked for while an outer call holds its state: it
        // renders again once it shows.
        let prop = [(Arc::<str>::from("any"), Some(JsonValue::from(1)))];
        view.state_mut().style.hidden = true;
        assert!(props(&surface, &view, &prop));
        surface.step_frame_clients_at(t);
        t += 1.0 / 60.0;
        {
            let _held = view.state_mut();
            reveal();
        }
        ready(&surface);
        surface.take_events();
        view.state_mut().style.hidden = false;
        let start = Instant::now();
        loop {
            reveal();
            surface.step_frame_clients_at(t);
            t += 1.0 / 60.0;
            ready(&surface);
            if drawn(&surface.take_events()) {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "a view in sight again renders"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        apply(&surface, &[MountItem::Delete { id }]);
        assert!(!has(&surface, id));
        clear(&surface);
        assert!(!surface.gpu.borrow().ticking);
    }
    /// A GPU view in a window of the app's own that comes back into sight is
    /// found by that window's next frame, with no other window drawn and none
    /// resized.
    #[test]
    fn a_frame_of_an_app_window_finds_the_view_that_came_back() {
        use windows::Win32::UI::WindowsAndMessaging::{
            DestroyWindow, SW_SHOWNOACTIVATE, ShowWindow,
        };

        if !cfg!(feature = "shader") {
            return;
        }
        let app = crate::app::AppView::new(None, Default::default()).unwrap();
        let surface = app.surface();
        let (window, page, id): (NodeId, NodeId, NodeId) = (7, 8, 9);
        let hwnd = crate::app_window::tests::open_test_window(surface, window, None);
        // SAFETY: shows the test's own window without activation.
        let _ = unsafe { ShowWindow(hwnd, SW_SHOWNOACTIVATE) };
        let frame = crate::geom::rect(10.0, 10.0, 40.0, 30.0);
        for (id, parent) in [(page, window), (id, page)] {
            apply(
                surface,
                &[
                    MountItem::Create {
                        id,
                        kind: ViewKind::View,
                    },
                    MountItem::Insert {
                        parent,
                        child: id,
                        before: None,
                    },
                    MountItem::Frame { id, frame },
                ],
            );
        }
        let page = surface.view(page).expect("the page");
        page.state_mut().style.hidden = true;
        apply(
            surface,
            &[MountItem::GpuView {
                id,
                source: Some(nsh_gpu::renderer_source(|| Red)),
            }],
        );
        let waits = || {
            let gpu = surface.gpu.borrow();
            gpu.views.as_ref().is_some_and(GpuViews::due_out_of_sight)
        };
        surface.step_frame_clients_at(1.0);
        let hidden = waits();
        page.state_mut().style.hidden = false;
        let still = waits();
        crate::app_window::tests::paint_test_window(surface, window);
        let after = waits();

        clear(surface);
        crate::app_window::close_all(surface);
        // SAFETY: the test app host window.
        let _ = unsafe { DestroyWindow(app.hwnd()) };
        assert!(hidden, "its page is hidden: the frame due waits");
        assert!(still, "nothing has looked for it yet");
        assert!(!after, "the window's frame found it in sight again");
    }
}
