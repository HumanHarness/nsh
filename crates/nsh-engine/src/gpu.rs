//! GPU views' runtime (feature `shader`): the renderers apps write with
//! wgpu (`nsh_gpu::GpuRenderer`) run on a render thread of the surface's,
//! and the platform shows their frames under the views' children as it
//! shows a shader's.
//!
//! A backend keeps one [`GpuViews`] per surface and feeds it what the core
//! mounts: a view's renderer ([`GpuViews::set`], from
//! `MountItem::GpuView`), its props ([`GpuViews::set_props`]), its animated
//! props ([`GpuViews::set_animated`], from the animator's
//! `write_components`) and its size ([`GpuViews::set_size`]). The first view starts the render thread,
//! which opens the device (a high-performance adapter with all of its
//! features and limits), so a surface without GPU views opens none and the
//! main thread never waits for one. Once the surface has had no view for
//! [`KEEP_DEVICE`], the thread lets go of the device, and opens another for
//! the next view.
//!
//! On its frame clock, while [`GpuViews::wants_frame`], the backend calls
//! [`GpuViews::tick`]: it asks the render thread for the frames due (a view
//! whose renderer animates, or that changed) and collects the frames done,
//! naming the views whose frame is new. The render thread draws each due
//! view into its [`FrameTarget`] (a surface on Apple platforms and Windows
//! where the backend shows them, else a texture read back), its lock held
//! only to pick the destination and to submit, never while the renderer
//! encodes; a view with no destination free (the GPU is behind) waits for
//! the next tick. The renderer's events come back with
//! [`GpuViews::take_events`].
//!
//! A backend that knows its display's timing tells it before each tick
//! ([`GpuViews::set_display`]): when what the tick shows reaches the screen,
//! and the refresh period. Each frame collected says how many display
//! frames it took from the tick that asked for it to the tick that showed
//! it, and the frames asked after it are told when they will be on screen
//! by that count (`GpuFrame::shown_at`), and for how long each stays
//! (`GpuFrame::refresh_period`), so a renderer playing on a clock draws
//! what is due then. A renderer that keeps the frame on screen
//! (`GpuFrame::keep`) submits nothing and shows nothing new.
//!
//! On Android the frames are presented to an `ANativeWindow` of a
//! `TextureView` the backend gives each view ([`GpuViews::show_on_window`]),
//! never read back: a view renders only while it has one, the render thread
//! presenting straight into the window's buffers, which HWUI composes under
//! the view's children. Android replaces the window as it likes (the app
//! goes to the background and comes back): the backend passes the new one,
//! and the render thread lets go of the old one's surface before it lets go
//! of the window, then renders into the new one at once.

use std::{
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use nsh_core::{
    JsonValue, NodeId, Rgba,
    animation::AnimatedPropValue,
    geometry::{Points, Size},
    gpu::GpuSource,
};
use nsh_gpu::{GpuContext, GpuEvent, GpuFrame, GpuFrameParts, GpuRenderer, GpuWaker};
use rustc_hash::FxHashMap;

#[cfg(windows)]
use crate::shader_frame::SharedTexture;
use crate::{
    frames::FrameTarget,
    shader_frame::{Frame, MAX_SIDE, PixelFormat},
};

/// How long the render thread keeps its device with no view to render: a view
/// that comes back soon (another page, a window opened again) finds it open.
///
/// A device holds more than its views made with it. wgpu keeps every command
/// encoder it ever used, and on Direct3D 12 each keeps the memory of the
/// largest frame it recorded: hundreds of MB for a heavy frame, returned only
/// with the device.
const KEEP_DEVICE: Duration = Duration::from_secs(30);

/// The device GPU views render with.
#[derive(Clone)]
struct Device {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Set by wgpu's device-lost callback: idle completion polling stops
    /// instead of polling a dead device forever, and the render thread opens
    /// another ([`Ended::Lost`]).
    lost: Arc<AtomicBool>,
    /// It finished a frame before it was lost, if it was.
    finished: Arc<AtomicBool>,
    /// Android: the instance and adapter the device came from, which make
    /// and configure the surfaces of the views' windows.
    #[cfg(target_os = "android")]
    instance: wgpu::Instance,
    #[cfg(target_os = "android")]
    adapter: wgpu::Adapter,
    vulkan_guard: Option<Arc<crate::vulkan_guard::VulkanGuard>>,
}

/// Opens the device views render with: a high-performance adapter, the
/// first backend whose device opens (the shaders' order), with all of the
/// adapter's features and limits; `None` where no GPU answers. Once it is
/// lost, the render thread hears of it by `to_render`.
fn open_device(
    vulkan_guard: Option<Arc<crate::vulkan_guard::VulkanGuard>>,
    to_render: &ToRender,
) -> Option<Device> {
    let order = crate::shader::backend_order();
    let mut last = None;
    for (i, &backends) in order.iter().enumerate() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            // Release-build flags in every build: keep indirect-call
            // validation (renderers are app code), but never enable backend
            // validation layers; D3D12's debug layer is process-wide and
            // removes the shaders' existing device.
            flags: wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL.with_env(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })) {
                Ok(adapter) => adapter,
                Err(e) => {
                    last = Some(format!("no GPU adapter ({e})"));
                    continue;
                }
            };
        let info = adapter.get_info();
        if !crate::shader::takes(&info, i + 1 == order.len(), vulkan_guard.as_deref()) {
            continue;
        }
        let trying_vulkan = info.backend == wgpu::Backend::Vulkan;
        if trying_vulkan && let Some(guard) = &vulkan_guard {
            guard.begin_vulkan(&info);
        }
        // Every stable feature: experimental ones need an opt-in wgpu
        // refuses a device without. Exclude `MAPPABLE_PRIMARY_BUFFERS` on
        // discrete GPUs where wgpu warns that it is a performance footgun.
        let mut required_features = adapter.features() - wgpu::Features::all_experimental_mask();
        if info.device_type == wgpu::DeviceType::DiscreteGpu {
            required_features.remove(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        }
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("nsh GPU views"),
            required_features,
            required_limits: adapter.limits(),
            // The default (`Performance`) reserves memory in blocks of 64 MB
            // and more; a view's buffers and textures rarely fill one, and
            // drivers that bill a block when it is reserved (Android phones)
            // count all of it against the app.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        };
        match pollster::block_on(adapter.request_device(&descriptor)) {
            Ok((device, queue)) => {
                device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
                    log::warn!("GPU views: {e}");
                }));
                let lost = Arc::new(AtomicBool::new(false));
                let lost_cb = Arc::clone(&lost);
                let to_render = to_render.clone();
                device.set_device_lost_callback(move |reason, msg| {
                    lost_cb.store(true, Ordering::Release);
                    // Told by whichever thread polls: the render thread may
                    // wait for a command.
                    let to_render = to_render.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(tx) = &*to_render {
                        let _ = tx.send(Command::Lost);
                    }
                    log::warn!("GPU views: device lost ({reason:?}): {msg}");
                });
                log::debug!("GPU views: {info:?}");
                return Some(Device {
                    device,
                    queue,
                    lost,
                    finished: Arc::default(),
                    #[cfg(target_os = "android")]
                    instance,
                    #[cfg(target_os = "android")]
                    adapter,
                    vulkan_guard: trying_vulkan.then_some(vulkan_guard).flatten(),
                });
            }
            Err(e) => {
                if trying_vulkan && let Some(guard) = &vulkan_guard {
                    guard.cancel_vulkan();
                }
                let backend = info.backend;
                last = Some(format!("no GPU device on {backend} ({e})"));
            }
        }
    }
    log::warn!("GPU views: {}; they draw nothing", last.unwrap_or_default());
    None
}

/// What the main thread and the render thread share of a view.
#[derive(Default)]
struct Shared {
    frames: Mutex<SharedFrames>,
    /// A frame is due: something changed, or its renderer animates.
    due: AtomicBool,
    /// Set by [`GpuWaker::wake`] from an external thread.
    external_dirty: AtomicBool,
    /// Generation of the active [`GpuWaker`]: bumped when a renderer is
    /// replaced, cleared, or removed so stale wakers become no-ops.
    waker_gen: AtomicUsize,
    /// Out of sight ([`GpuViews::set_hidden`]): rendered once it shows.
    hidden: AtomicBool,
    /// A frame was asked of the render thread ([`GpuViews::tick`]) and its
    /// round is not over: the render thread wakes the main thread when it
    /// is, so a view whose renderer does not animate needs no display
    /// frames meanwhile.
    asked: AtomicBool,
    /// Its renderer animates (renders on every display frame), as the
    /// render thread last saw.
    animates: AtomicBool,
    /// Android: its frames have a window to go to
    /// ([`GpuViews::show_on_window`]); set by the render thread once it made
    /// a surface on it, cleared when it let go of it. Without one it renders
    /// nothing.
    #[cfg(target_os = "android")]
    windowed: AtomicBool,
}

impl Shared {
    fn frames(&self) -> MutexGuard<'_, SharedFrames> {
        self.frames.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The frames, for the main thread: `None` while the render thread holds
    /// them (picking a destination, which on Android may wait for the
    /// window's next free buffer, or submitting), so the main thread never
    /// waits for it.
    fn try_frames(&self) -> Option<MutexGuard<'_, SharedFrames>> {
        match self.frames.try_lock() {
            Ok(frames) => Some(frames),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Whether its frames can go anywhere: on Android, to a window.
    #[cfg(target_os = "android")]
    fn shows(&self) -> bool {
        self.windowed.load(Ordering::Acquire)
    }

    /// Whether its frames can go anywhere: read back or to surfaces, always.
    #[cfg(not(target_os = "android"))]
    fn shows(&self) -> bool {
        true
    }
}

#[derive(Default)]
struct SharedFrames {
    target: FrameTarget,
    presentation: Presentation,
    /// The display frame of the tick that asked for the newest frame
    /// submitted ([`Display::n`]; none: the tick had no display timing).
    asked: Option<u64>,
    /// Display frames between the tick that asks for a frame and the tick
    /// that shows it, as the last frame collected took ([`Lag`]).
    lag: Lag,
}

/// Display frames between the tick that asks for a frame and the tick that
/// shows it: the render thread renders after the tick asking, and the
/// frame is collected by a later one once the GPU is done (one, unless the
/// GPU or the renderer took longer). Counted in the display frames that had
/// a tick, not in time: a tick that comes late (the compositor or the main
/// thread was held up) shows a frame late that was ready long before, and
/// says nothing of the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lag(u32);

impl Default for Lag {
    fn default() -> Self {
        Self(1)
    }
}

/// The most display frames [`Lag`] counts: a frame shown later than that
/// was held up (a stall), not a sign of how long the next will take.
const MAX_LAG: u32 = 4;

impl Lag {
    /// The lag of a frame asked by the display frame `asked` and shown by
    /// the one `shown` ([`Display::n`]). A second tick in the refresh the
    /// frame was asked at may show it at once, which says nothing of the
    /// next: the first display frame to show that is the one after it.
    fn of(asked: u64, shown: u64) -> Option<Self> {
        let frames = u32::try_from(shown.checked_sub(asked)?).ok()?;
        (1..=MAX_LAG).contains(&frames).then_some(Self(frames))
    }
}

/// A display frame, as the backend tells it ([`GpuViews::set_display`]):
/// when what a tick shows reaches the screen, and the refresh period.
#[derive(Clone, Copy, Debug)]
struct Display {
    shown: Instant,
    period: Duration,
    /// Which display frame it is, counted from the first told.
    n: u64,
}

/// Lag can shrink by several refreshes in one tick. Two successive
/// frames can then target the same refresh, never an earlier one.
/// Untimed ticks give no prediction and retain the view's last bound.
fn presentation_target(
    last: &mut Option<Instant>,
    display: Option<Display>,
    lag: Lag,
) -> Option<Instant> {
    let predicted = display?.shown_after(lag);
    let target = predicted.max(last.unwrap_or(predicted));
    *last = Some(target);
    Some(target)
}

impl Display {
    /// When a frame asked for at this display frame reaches the screen,
    /// `lag` display frames on.
    fn shown_after(&self, lag: Lag) -> Instant {
        self.shown + self.period * lag.0
    }
}

/// What the platform last received, independent of the render target's
/// current surface pool, which can change before a new frame is collected.
#[derive(Default, PartialEq, Eq)]
enum Presentation {
    #[default]
    Empty,
    Frame,
    /// A displayed frame was retired and the platform has yet to be told.
    ClearPending,
}

/// What the main thread asks of the render thread.
enum Command {
    Set(NodeId, Arc<Shared>, Option<GpuSource>),
    Props(NodeId, Vec<(Arc<str>, Option<JsonValue>)>),
    Number(NodeId, Arc<str>, f64),
    Color(NodeId, Arc<str>, Rgba),
    Size(NodeId, (u32, u32), f32),
    #[cfg(any(target_vendor = "apple", windows))]
    Surfaces(NodeId, bool),
    #[cfg(target_os = "android")]
    Window(NodeId, Option<Window>),
    Remove(NodeId),
    /// Render the views due, asked at a display frame (none: the backend
    /// does not tell its timing, or the tick was not on the display's
    /// clock).
    Frame(Option<Display>),
    /// The device was lost.
    Lost,
}

/// What a device tells the render thread by; nothing once the
/// [`GpuViews`] went, so that the thread ends.
type ToRender = Arc<Mutex<Option<mpsc::Sender<Command>>>>;

/// Android: a view's `ANativeWindow` and what keeps it alive
/// ([`GpuViews::show_on_window`]). The render thread keeps it beside the
/// surface it made on it, and drops it only after that surface.
#[cfg(target_os = "android")]
struct Window {
    window: std::ptr::NonNull<std::ffi::c_void>,
    _keep: Box<dyn std::any::Any + Send>,
}

// SAFETY: an `ANativeWindow` is reference counted and may be used and
// released on any thread; what keeps it alive is `Send`.
#[cfg(target_os = "android")]
unsafe impl Send for Window {}

/// What the render thread gives back.
#[derive(Default)]
struct Outbox {
    events: Vec<(NodeId, Arc<str>, JsonValue)>,
}

/// A wake-up of the main thread ([`GpuViews::on_ready`]).
type Wake = Arc<dyn Fn() + Send + Sync>;

/// The render thread's handle.
struct Worker {
    tx: mpsc::Sender<Command>,
    lost: ToRender,
    /// Joined when the views go, so the device is gone with them.
    thread: Option<std::thread::JoinHandle<()>>,
    device: Arc<Mutex<Opened>>,
}

/// The render thread's device, as the main thread sees it.
#[derive(Clone, Default)]
enum Opened {
    /// Not yet, or let go of ([`KEEP_DEVICE`]).
    #[default]
    No,
    /// No GPU answered: not asked again.
    NoGpu,
    Yes(Device),
}

impl Worker {
    fn opened(&self) -> Opened {
        self.device
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// The main thread's side of a view.
#[derive(Default)]
struct View {
    shared: Arc<Shared>,
    /// Its size in pixels and its scale, as last sent.
    pixels: (u32, u32),
    scale: f32,
    /// The names of its props bound to animated values, made once.
    names: Names,
}

impl View {
    fn needs_render(&self) -> bool {
        self.due() && !self.shared.hidden.load(Ordering::Acquire) && !self.awaits_round()
    }

    /// A frame was asked of a renderer that does not animate and the render
    /// thread has yet to end its round, which wakes the main thread: the
    /// display clock need not run for it meanwhile. One that animates is
    /// asked on every display frame, as before.
    fn awaits_round(&self) -> bool {
        self.shared.asked.load(Ordering::SeqCst) && !self.shared.animates.load(Ordering::Acquire)
    }

    /// A frame is due and it could show one, in sight or not.
    fn due(&self) -> bool {
        // `SeqCst` pairs with `external_dirty.swap(true, SeqCst)` and each
        // backend's `ticking.store(false, SeqCst)` / `ticking.load(SeqCst)`
        // Dekker handshake so a wake cannot be missed on weakly-ordered CPUs.
        (self.shared.due.load(Ordering::SeqCst)
            || self.shared.external_dirty.load(Ordering::SeqCst))
            && has_area(self.pixels)
            && self.shared.shows()
    }
}

/// A view's animated prop names: the animator names the prop with each
/// value it moves, on every display frame it changes, and each command to
/// the render thread shares the name made the first time rather than
/// making one. They go with the view.
#[derive(Default)]
struct Names(Vec<Arc<str>>);

impl Names {
    /// A view binds a few props: one that made up more names than this
    /// starts over, so its names stay bounded while it lives.
    const MAX: usize = 64;

    /// The name `name`, made the first time it is asked for.
    fn get(&mut self, name: &str) -> Arc<str> {
        for known in &self.0 {
            if **known == *name {
                return known.clone();
            }
        }
        if self.0.len() == Self::MAX {
            self.0.clear();
        }
        let name: Arc<str> = name.into();
        self.0.push(name.clone());
        name
    }
}

/// The GPU views of a surface: their renderers on a render thread, their
/// frames for the backend to show.
pub struct GpuViews {
    format: PixelFormat,
    views: FxHashMap<NodeId, View>,
    worker: Option<Worker>,
    outbox: Arc<Mutex<Outbox>>,
    wake: Arc<Mutex<Option<Wake>>>,
    vulkan_guard: Option<Arc<crate::vulkan_guard::VulkanGuard>>,
    /// The display frame of the next tick ([`Self::set_display`]).
    display: Option<Display>,
    /// [`KEEP_DEVICE`]; tests wait less.
    keep_device: Duration,
    /// The display frames told so far, and when the last is shown.
    displays: u64,
    last_shown: Option<Instant>,
}

impl GpuViews {
    /// No views yet; read-back frames in `format`.
    pub fn new(format: PixelFormat) -> Self {
        Self::new_with_vulkan_guard(format, None)
    }

    /// As [`Self::new`], consulting and updating Android's Vulkan crash guard.
    #[doc(hidden)]
    pub fn new_with_vulkan_guard(
        format: PixelFormat,
        vulkan_guard: Option<Arc<crate::vulkan_guard::VulkanGuard>>,
    ) -> Self {
        Self {
            format,
            views: FxHashMap::default(),
            worker: None,
            outbox: Default::default(),
            wake: Default::default(),
            vulkan_guard,
            display: None,
            keep_device: KEEP_DEVICE,
            displays: 0,
            last_shown: None,
        }
    }

    /// Calls `f`, on the render thread, when it has something for the main
    /// thread: frames submitted or cleared (reported by a later [`Self::tick`]) or
    /// events ([`Self::take_events`]). A backend that ticks only while
    /// [`Self::wants_frame`] needs none; one that sleeps wakes on it.
    /// Replaces the last `f`.
    pub fn on_ready(&self, f: impl Fn() + Send + Sync + 'static) {
        *self.wake.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(f));
    }

    fn send(&mut self, command: Command) {
        let worker = self.worker.get_or_insert_with(|| {
            start(
                self.format,
                self.outbox.clone(),
                self.wake.clone(),
                self.vulkan_guard.clone(),
                self.keep_device,
            )
        });
        // The thread ends only when `tx` drops: it is there.
        let _ = worker.tx.send(command);
    }

    /// View `id`'s renderer (`MountItem::GpuView`): a new one from
    /// `source`, which renders a frame; `None` lets the old one go and the
    /// view draws nothing.
    pub fn set(&mut self, id: NodeId, source: Option<GpuSource>) {
        let shared = self.views.entry(id).or_default().shared.clone();
        shared.due.store(source.is_some(), Ordering::Release);
        self.send(Command::Set(id, shared, source));
    }

    /// Props of view `id` changed (`MountItem::ComponentProps`; `None`
    /// removes one).
    pub fn set_props(&mut self, id: NodeId, props: &[(Arc<str>, Option<JsonValue>)]) {
        if !self.views.contains_key(&id) || props.is_empty() {
            return;
        }
        self.mark_due(id);
        self.send(Command::Props(id, props.to_vec()));
    }

    /// View `id`'s prop `name`, bound to an animated value, moved to
    /// `value` (the animator's `write_components`: on the display frames it
    /// changes, without JS).
    pub fn set_animated(&mut self, id: NodeId, name: &str, value: AnimatedPropValue) {
        let Some(view) = self.views.get_mut(&id) else {
            return;
        };
        let command = match value {
            AnimatedPropValue::Number(n) => Command::Number(id, view.names.get(name), n),
            AnimatedPropValue::Color(argb) => {
                Command::Color(id, view.names.get(name), argb_color(argb))
            }
            _ => return,
        };
        self.mark_due(id);
        self.send(command);
    }

    /// Whether view `id` is a GPU view ([`Self::set`] made it).
    pub fn has(&self, id: NodeId) -> bool {
        self.views.contains_key(&id)
    }

    /// View `id`'s size in points and the pixels per point it shows at: a
    /// frame of the new size follows. Frames are at most [`MAX_SIDE`]
    /// pixels a side (larger views render at a lower scale).
    pub fn set_size(&mut self, id: NodeId, size: Size<Points>, scale: f32) {
        let Some(view) = self.views.get_mut(&id) else {
            return;
        };
        let (pixels, scale) = pixels(size, scale);
        if view.pixels == pixels && view.scale == scale {
            return;
        }
        view.pixels = pixels;
        view.scale = scale;
        self.mark_due(id);
        self.send(Command::Size(id, pixels, scale));
    }

    /// Renders view `id`'s frames into surfaces the backend shows as they
    /// are (`true`) rather than reading them back, as
    /// [`crate::shader::ShaderView::show_on_surfaces`] does.
    #[cfg(any(target_vendor = "apple", windows))]
    pub fn show_on_surfaces(&mut self, id: NodeId, on: bool) {
        if !self.views.contains_key(&id) {
            return;
        }
        self.mark_due(id);
        self.send(Command::Surfaces(id, on));
    }

    /// Android: presents view `id`'s frames to `window` (an `ANativeWindow`,
    /// such as a `TextureView`'s `Surface`'s), with no read-back; `None` lets
    /// go of the one before. A view renders only while it has a window: the
    /// render thread makes a surface on the new one and renders a frame into
    /// it at once, so a window Android replaced (the app came back from the
    /// background) shows the view again without waiting for a change. The
    /// second element keeps the window alive: it is dropped, on the render
    /// thread, only after the surface made on the window. Ignored for a view
    /// that is no GPU view.
    ///
    /// # Safety
    ///
    /// The window must stay valid while the value given with it lives.
    #[cfg(target_os = "android")]
    pub unsafe fn show_on_window(
        &mut self,
        id: NodeId,
        window: Option<(
            std::ptr::NonNull<std::ffi::c_void>,
            Box<dyn std::any::Any + Send>,
        )>,
    ) {
        if !self.views.contains_key(&id) {
            return;
        }
        let window = window.map(|(window, keep)| Window {
            window,
            _keep: keep,
        });
        self.send(Command::Window(id, window));
    }

    /// View `id` is deleted: its renderer goes.
    pub fn remove(&mut self, id: NodeId) {
        if let Some(view) = self.views.remove(&id) {
            view.shared.waker_gen.fetch_add(1, Ordering::AcqRel);
            view.shared.external_dirty.store(false, Ordering::Release);
            view.shared.due.store(false, Ordering::Release);
            self.send(Command::Remove(id));
        }
    }

    /// View `id` went out of sight (`true`: scrolled away, under another
    /// page, in a hidden window) or came back: out of sight it renders no
    /// frame, and its frames due wait for it.
    pub fn set_hidden(&mut self, id: NodeId, hidden: bool) {
        if let Some(view) = self.views.get(&id) {
            view.shared.hidden.store(hidden, Ordering::Release);
        }
    }

    fn mark_due(&self, id: NodeId) {
        if let Some(view) = self.views.get(&id) {
            view.shared.due.store(true, Ordering::Release);
        }
    }

    /// Whether a call to [`Self::tick`] has something to do: a frame due,
    /// one on its way back, or a displayed frame being cleared.
    pub fn wants_frame(&self) -> bool {
        self.views.values().any(|v| {
            v.needs_render()
                || v.shared.try_frames().is_none_or(|frames| {
                    frames.presentation == Presentation::ClearPending
                        || frames.target.pending()
                        || (!has_area(v.pixels) && frames.presentation == Presentation::Frame)
                })
        })
    }

    /// TRACE (#3001): what decides whether each view renders.
    pub fn trace(&self) -> String {
        let mut out = String::new();
        for (id, v) in &self.views {
            let s = &v.shared;
            let frames = s.try_frames().map_or("busy".into(), |f| {
                format!(
                    "{} pending={}",
                    match f.presentation {
                        Presentation::Frame => "frame",
                        Presentation::ClearPending => "clear-pending",
                        _ => "empty",
                    },
                    f.target.pending()
                )
            });
            out += &format!(
                "[view {id} {}x{} hidden={} due={} dirty={} asked={} animates={} {frames}]",
                v.pixels.0,
                v.pixels.1,
                s.hidden.load(Ordering::Acquire),
                s.due.load(Ordering::SeqCst),
                s.external_dirty.load(Ordering::SeqCst),
                s.asked.load(Ordering::SeqCst),
                s.animates.load(Ordering::Acquire),
            );
        }
        out
    }

    /// Whether a view out of sight ([`Self::set_hidden`]) has a frame due,
    /// which it renders once it shows again. A backend that hears of no view
    /// coming back into sight keeps asking on its frame clock while this
    /// holds (and its window shows), as it asks for shader views.
    pub fn due_out_of_sight(&self) -> bool {
        self.views
            .values()
            .any(|v| v.due() && v.shared.hidden.load(Ordering::Acquire))
    }

    /// The next [`Self::tick`] is on the display's clock: what it shows
    /// reaches the screen at `shown`, and the display refreshes every
    /// `period`. Frames collected then measure how long frames take to be
    /// shown, and frames asked then are told when they will be
    /// (`GpuFrame::shown_at`). A tick without it (off the display's clock,
    /// or a backend that cannot tell) measures nothing and tells nothing.
    pub fn set_display(&mut self, shown: Instant, period: Duration) {
        // Another tick for the refresh of the last one counts no more.
        let next = (self.last_shown).is_none_or(|last| shown > last + period / 2);
        if next {
            self.displays += 1;
            self.last_shown = Some(shown);
        }
        self.display = Some(Display {
            shown,
            period,
            n: self.displays,
        });
    }

    /// Asks the render thread for the frames due, and collects the frames
    /// done: the views whose displayed frame changed, which the backend
    /// draws again (`f(id)`).
    pub fn tick(&mut self, mut f: impl FnMut(NodeId)) {
        let display = self.display.take();
        // Collect first: a collected frame frees its read-back buffer, so the
        // frame asked for below has one to render into instead of being
        // skipped while the GPU is only one frame ahead.
        if let Some(Opened::Yes(device)) = self.worker.as_ref().map(Worker::opened) {
            let _ = device.device.poll(wgpu::PollType::Poll);
            for (&id, view) in &self.views {
                let changed = {
                    // Held by the render thread: collected on a later tick.
                    let Some(mut frames) = view.shared.try_frames() else {
                        continue;
                    };
                    if has_area(view.pixels) && frames.target.collect() {
                        frames.presentation = Presentation::Frame;
                        // How many display frames this one took to be shown.
                        if let (Some(asked), Some(display)) = (frames.asked, display)
                            && let Some(lag) = Lag::of(asked, display.n)
                        {
                            frames.lag = lag;
                        }
                        true
                    } else if frames.presentation == Presentation::ClearPending {
                        frames.presentation = Presentation::Empty;
                        true
                    } else {
                        false
                    }
                };
                if changed {
                    f(id);
                }
            }
        }
        let mut asked = false;
        for view in self.views.values().filter(|v| v.needs_render()) {
            view.shared.asked.store(true, Ordering::SeqCst);
            asked = true;
        }
        if asked {
            self.send(Command::Frame(display));
        }
    }

    /// Whether the views want display frames only to collect frames the
    /// GPU still renders: a backend that can hear when it is done
    /// ([`Self::when_done`]) lets its display clock rest meanwhile.
    pub fn waits_on_gpu(&self) -> bool {
        let mut on_gpu = false;
        for v in self.views.values() {
            if v.needs_render() {
                return false;
            }
            let Some(frames) = v.shared.try_frames() else {
                return false;
            };
            if frames.presentation == Presentation::ClearPending
                || (!has_area(v.pixels) && frames.presentation == Presentation::Frame)
            {
                return false;
            }
            match frames.target.on_gpu() {
                Some(true) => on_gpu = true,
                Some(false) => {}
                // A frame done, or on its way in a way only a poll tells.
                None => return false,
            }
        }
        on_gpu
    }

    /// Calls `f`, on a thread of the GPU driver's, once the GPU finished the
    /// frames submitted so far: a backend ticks then to collect them
    /// instead of on every display frame while [`Self::waits_on_gpu`].
    /// `false` (and `f` dropped) where the device cannot tell.
    pub fn when_done(&self, f: impl FnOnce() + Send + 'static) -> bool {
        #[cfg(target_vendor = "apple")]
        if let Some(Opened::Yes(device)) = self.worker.as_ref().map(Worker::opened) {
            return crate::shader_surfaces::when_done(&device.queue, f);
        }
        drop(f);
        false
    }

    /// The events the renderers emitted since the last call: the view,
    /// the event's name and its data, which the backend reports as the
    /// view's `NativeEvent`.
    pub fn take_events(&mut self) -> Vec<(NodeId, Arc<str>, JsonValue)> {
        std::mem::take(
            &mut self
                .outbox
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .events,
        )
    }

    /// Calls `f` with view `id`'s last frame read back (empty until one
    /// is, and while its frames go to surfaces).
    pub fn with_frame<T>(&self, id: NodeId, f: impl FnOnce(&Frame) -> T) -> Option<T> {
        let view = self.views.get(&id)?;
        Some(f(view.shared.frames().target.frame()))
    }

    /// Windows: the texture of view `id`'s last frame, while its frames go
    /// to textures. Each call is a draw: the backend signals the value
    /// returned once its frame is submitted.
    #[cfg(windows)]
    pub fn surface(&self, id: NodeId) -> Option<SharedTexture> {
        self.views.get(&id)?.shared.frames().target.surface()
    }

    /// Apple: calls `f` with the surface of view `id`'s last frame, while
    /// its frames go to surfaces.
    #[cfg(target_vendor = "apple")]
    pub fn with_surface<T>(
        &self,
        id: NodeId,
        f: impl FnOnce(&objc2_io_surface::IOSurfaceRef) -> T,
    ) -> Option<T> {
        let view = self.views.get(&id)?;
        let frames = view.shared.frames();
        frames.target.surface().map(f)
    }
}

impl Drop for GpuViews {
    fn drop(&mut self) {
        for view in self.views.values() {
            view.shared.waker_gen.fetch_add(1, Ordering::AcqRel);
        }
        *self.wake.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// A color of the animator's (`0xAARRGGBB`).
fn argb_color(argb: u32) -> Rgba {
    nsh_core::color::rgba(argb.rotate_left(8))
}

/// A frame's size in pixels for a view of `size` points at `scale`, and the
/// scale it renders at: at most [`MAX_SIDE`] pixels a side.
fn pixels(size: Size<Points>, scale: f32) -> ((u32, u32), f32) {
    let (w, h) = (size.width.0, size.height.0);
    if w <= 0.0 || h <= 0.0 {
        return ((0, 0), scale);
    }
    let mut scale = scale.max(0.0);
    let side = w.max(h) * scale;
    if side > MAX_SIDE as f32 {
        scale *= MAX_SIDE as f32 / side;
    }
    (
        ((w * scale).round() as u32, (h * scale).round() as u32),
        scale,
    )
}

fn has_area((width, height): (u32, u32)) -> bool {
    width != 0 && height != 0
}

/// The last value of a renderer's prop.
enum Prop {
    Json(JsonValue),
    Number(f64),
    Color(Rgba),
}

/// A view on the render thread.
struct RenderView {
    shared: Arc<Shared>,
    /// What made its renderer and the props it was given, which make another
    /// on a new device ([`RenderView::reopen`]), in the order first given.
    source: Option<GpuSource>,
    props: Vec<(Arc<str>, Prop)>,
    /// Its frames go to surfaces ([`Command::Surfaces`]).
    #[cfg(any(target_vendor = "apple", windows))]
    on_surfaces: bool,
    renderer: Option<Box<dyn GpuRenderer>>,
    made: Instant,
    last_target: Option<Instant>,
    pixels: (u32, u32),
    scale: f32,
    /// Something changed since its last frame.
    dirty: bool,
    /// The size of the frame its renderer submitted last, the one it can
    /// keep. `None` before its first and once the view was cleared.
    submitted: Option<(u32, u32)>,
    /// Android: the window its frames are presented to, kept alive while
    /// the surface made on it lives ([`Drop`]).
    #[cfg(target_os = "android")]
    window: Option<Window>,
}

#[cfg(target_os = "android")]
impl Drop for RenderView {
    /// The surface made on its window goes before the window: `shared`
    /// may outlive this view (the main thread's side holds it too).
    fn drop(&mut self) {
        if let Some(window) = self.window.take() {
            self.shared.frames().target.drop_window();
            drop(window);
        }
    }
}

impl RenderView {
    /// A renderer made from its source for `device`, in place of the one it
    /// had, with the props given since.
    fn open(&mut self, device: Option<&Device>, wake: &Arc<Mutex<Option<Wake>>>) {
        self.submitted = None;
        self.made = Instant::now();
        self.dirty = true;
        self.shared.external_dirty.store(false, Ordering::Release);
        // The old one goes first: two never hold the view's GPU memory.
        self.renderer = None;
        self.renderer = self.source.as_ref().and_then(nsh_gpu::make_renderer);
        if let (Some(device), Some(renderer)) = (device, self.renderer.as_mut()) {
            let waker = make_waker(&self.shared, wake);
            renderer.prepare(&GpuContext::new(&device.device, &device.queue).with_waker(waker));
        } else {
            // Invalidate any waker owned by a previous renderer on this view.
            self.shared.waker_gen.fetch_add(1, Ordering::AcqRel);
        }
        if let Some(renderer) = self.renderer.as_mut() {
            for (name, value) in &self.props {
                match value {
                    Prop::Json(value) => renderer.set_prop(name, Some(value)),
                    Prop::Number(value) => renderer.set_animated_number(name, *value),
                    Prop::Color(value) => renderer.set_animated_color(name, *value),
                }
            }
        }
        self.update_due();
    }

    /// `name`'s last value, for the renderer of another device.
    fn keep_prop(&mut self, name: Arc<str>, value: Option<Prop>) {
        let at = self.props.iter().position(|(n, _)| *n == name);
        match (at, value) {
            (Some(i), Some(value)) => self.props[i].1 = value,
            (Some(i), None) => drop(self.props.remove(i)),
            (None, Some(value)) => self.props.push((name, value)),
            (None, None) => {}
        }
    }

    /// Its device was lost: what it made there goes. The pixels last read
    /// back stay shown until a frame of the next device replaces them.
    fn close(&mut self) {
        self.renderer = None;
        self.shared.waker_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.frames().target.device_lost();
    }

    /// Goes on, after [`Self::close`], on the `device` opened in place of the
    /// lost one.
    fn reopen(&mut self, device: Option<&Device>, wake: &Arc<Mutex<Option<Wake>>>) {
        #[cfg(any(target_vendor = "apple", windows))]
        self.shared
            .frames()
            .target
            .show_on_surfaces(self.on_surfaces);
        self.open(device, wake);
        #[cfg(target_os = "android")]
        if let Some(window) = self.window.take() {
            show_on_window(self, device, Some(window));
        }
        self.shared.asked.store(false, Ordering::SeqCst);
    }

    fn update_due(&self) {
        let animates = self.renderer.as_ref().is_some_and(|r| r.animating());
        let due = self.renderer.is_some()
            && (self.dirty || self.shared.external_dirty.load(Ordering::Acquire) || animates);
        self.shared.animates.store(animates, Ordering::Release);
        self.shared.due.store(due, Ordering::Release);
    }
}

fn make_waker(shared: &Arc<Shared>, wake: &Arc<Mutex<Option<Wake>>>) -> GpuWaker {
    let generation = shared.waker_gen.fetch_add(1, Ordering::AcqRel) + 1;
    // Hold weak references so an external thread keeping a `GpuWaker` after the
    // view or `GpuViews` is dropped never retains GPU frame pools or surfaces.
    let shared: Weak<Shared> = Arc::downgrade(shared);
    let wake: Weak<Mutex<Option<Wake>>> = Arc::downgrade(wake);
    GpuWaker::new(move || {
        let Some(shared) = shared.upgrade() else {
            return;
        };
        if shared.waker_gen.load(Ordering::Acquire) != generation {
            return;
        }
        // Coalesce multiple external wakes before the next render into one host
        // wake-up. `SeqCst` pairs with the backend's `ticking` Dekker check in
        // `on_ready` and `View::due`. Note: the generation check and this swap
        // are not atomic together; if the renderer is replaced concurrently,
        // `render()` either draws one extra frame or clears `external_dirty`
        // when `renderer` is `None`.
        let was_dirty = shared.external_dirty.swap(true, Ordering::SeqCst);
        shared.due.store(true, Ordering::SeqCst);
        if !was_dirty && let Some(wake) = wake.upgrade() {
            let cb = wake.lock().unwrap_or_else(PoisonError::into_inner).clone();
            if let Some(cb) = cb {
                cb();
            }
        }
    })
}

/// Starts the render thread of a surface's views.
fn start(
    format: PixelFormat,
    outbox: Arc<Mutex<Outbox>>,
    wake: Arc<Mutex<Option<Wake>>>,
    vulkan_guard: Option<Arc<crate::vulkan_guard::VulkanGuard>>,
    keep_device: Duration,
) -> Worker {
    let (tx, rx) = mpsc::channel();
    let to_render: ToRender = Arc::new(Mutex::new(Some(tx.clone())));
    let lost = to_render.clone();
    let device: Arc<Mutex<Opened>> = Arc::default();
    let opened = device.clone();
    let spawned = std::thread::Builder::new()
        .name("nsh-gpu-views".into())
        .spawn(move || {
            let mut views = FxHashMap::default();
            let mut first = None;
            let mut device = open_device(vulkan_guard.clone(), &to_render);
            loop {
                let set = |to| *opened.lock().unwrap_or_else(PoisonError::into_inner) = to;
                set(device.clone().map_or(Opened::NoGpu, Opened::Yes));
                let ended = run(
                    device.as_ref(),
                    format,
                    first.take(),
                    &mut views,
                    &rx,
                    &outbox,
                    &wake,
                    keep_device,
                );
                set(Opened::No);
                match ended {
                    // Let go of with no view left: the next one opens another.
                    Ended::Idle => {
                        drop(device.take());
                        first = rx.iter().find(|c| !matches!(c, Command::Lost));
                        if first.is_none() {
                            return;
                        }
                        device = open_device(vulkan_guard.clone(), &to_render);
                    }
                    // What they made with the device goes first.
                    Ended::Gone => {
                        views.clear();
                        return;
                    }
                    // Its views go on, on another.
                    Ended::Lost => {
                        views.values_mut().for_each(RenderView::close);
                        let finished = (device.take())
                            .is_some_and(|device| device.finished.load(Ordering::Acquire));
                        // One lost before it finished a frame was lost to
                        // what the views draw: the next would be too.
                        device = if finished {
                            open_device(vulkan_guard.clone(), &to_render)
                        } else {
                            log::warn!(
                                "GPU views: the device was lost before a frame was done; \
                                 they draw nothing"
                            );
                            None
                        };
                        for view in views.values_mut() {
                            view.reopen(device.as_ref(), &wake);
                        }
                        notify(&wake);
                    }
                }
            }
        });
    let thread = match spawned {
        Ok(thread) => Some(thread),
        Err(e) => {
            log::warn!("GPU views: no render thread ({e}); they draw nothing");
            *device.lock().unwrap_or_else(PoisonError::into_inner) = Opened::NoGpu;
            None
        }
    };
    Worker {
        tx,
        lost,
        thread,
        device,
    }
}

impl Drop for Worker {
    /// Ends the render thread: its renderers and the device go before the
    /// surface does (at most a frame's encoding is waited for).
    fn drop(&mut self) {
        let (tx, _) = mpsc::channel();
        *self.lost.lock().unwrap_or_else(PoisonError::into_inner) = None;
        drop(std::mem::replace(&mut self.tx, tx));
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Why [`run`] returned.
#[derive(Debug, PartialEq)]
enum Ended {
    /// No view for as long as the device is kept without one.
    Idle,
    /// The [`GpuViews`] went.
    Gone,
    /// The device was lost (a driver reset or update, a GPU removed, an error
    /// the driver does not recover from): nothing renders on it any more.
    Lost,
}

/// Tells the main thread there is something for it ([`GpuViews::on_ready`]).
fn notify(wake: &Mutex<Option<Wake>>) {
    let cb = wake.lock().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(cb) = cb {
        cb();
    }
}

/// Waits for the next render-thread command, at most `keep` when given and no
/// callback is pending ([`Ended::Idle`] then). While `on_gpu_done` callbacks are
/// pending on a live device, polls with bounded exponential backoff
/// (`2 -> 4 -> 8 -> 16 -> max_backoff_ms`) until every pending callback has run
/// or the device is lost, so long GPU submissions never lose callbacks even
/// after the display clock stops.
fn recv_next_command(
    rx: &mpsc::Receiver<Command>,
    pending_gpu_done: &AtomicUsize,
    device_lost: Option<&AtomicBool>,
    poll_backoff_ms: &mut u64,
    max_backoff_ms: u64,
    keep: Option<Duration>,
    mut poll_device: impl FnMut(),
) -> Result<Command, Ended> {
    loop {
        let should_poll = device_lost.is_some_and(|lost| !lost.load(Ordering::Acquire))
            && pending_gpu_done.load(Ordering::Acquire) > 0;
        if should_poll {
            let before = pending_gpu_done.load(Ordering::Acquire);
            match rx.recv_timeout(Duration::from_millis(*poll_backoff_ms)) {
                Ok(cmd) => {
                    *poll_backoff_ms = 2;
                    return Ok(cmd);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    poll_device();
                    let after = pending_gpu_done.load(Ordering::Acquire);
                    if after < before {
                        *poll_backoff_ms = 2;
                    } else {
                        *poll_backoff_ms = (*poll_backoff_ms * 2).min(max_backoff_ms);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(Ended::Gone),
            }
        } else {
            *poll_backoff_ms = 2;
            return match keep {
                Some(keep) => rx.recv_timeout(keep).map_err(|e| match e {
                    mpsc::RecvTimeoutError::Timeout => Ended::Idle,
                    mpsc::RecvTimeoutError::Disconnected => Ended::Gone,
                }),
                None => rx.recv().map_err(|_| Ended::Gone),
            };
        }
    }
}

/// The render thread: takes the main thread's commands, renders the views
/// due when asked, until the [`GpuViews`] goes, `device` is lost or it had no
/// view for `keep`. `first` is a command already taken.
#[allow(clippy::too_many_arguments, reason = "render thread state")]
fn run(
    device: Option<&Device>,
    format: PixelFormat,
    mut first: Option<Command>,
    views: &mut FxHashMap<NodeId, RenderView>,
    rx: &mpsc::Receiver<Command>,
    outbox: &Mutex<Outbox>,
    wake: &Arc<Mutex<Option<Wake>>>,
    keep: Duration,
) -> Ended {
    let pending_gpu_done = Arc::new(AtomicUsize::new(0));
    let mut poll_backoff_ms: u64 = 2;
    loop {
        let next = first.take().map_or_else(
            || {
                recv_next_command(
                    rx,
                    &pending_gpu_done,
                    device.map(|d| d.lost.as_ref()),
                    &mut poll_backoff_ms,
                    32,
                    (views.is_empty() && device.is_some()).then_some(keep),
                    || {
                        if let Some(device) = device {
                            let _ = device.device.poll(wgpu::PollType::Poll);
                        }
                    },
                )
            },
            Ok,
        );
        let first = match next {
            Ok(command) => command,
            Err(ended) => return ended,
        };
        // Everything queued meanwhile, then one round of frames, at the
        // newest display frame asked.
        let mut frame = false;
        let mut display = None;
        for command in std::iter::once(first).chain(rx.try_iter()) {
            if let Command::Frame(at) = command {
                frame = true;
                display = at;
                continue;
            }
            frame |= apply(views, device, command, wake);
        }
        let Some(device) = device else {
            for view in views.values() {
                view.shared.due.store(false, Ordering::Release);
                view.shared.asked.store(false, Ordering::SeqCst);
            }
            continue;
        };
        if device.lost.load(Ordering::Acquire) {
            return if views.is_empty() {
                Ended::Idle
            } else {
                Ended::Lost
            };
        }
        if !frame {
            continue;
        }
        let mut events = Vec::new();
        let mut ready = false;
        for (&id, view) in views.iter_mut() {
            let begun = Instant::now();
            let was = (view.dirty, view.submitted, view.shared.hidden.load(Ordering::Acquire));
            let before = events.len();
            let changed = render(device, format, view, display, &pending_gpu_done, |e| {
                events.push((id, e.name, e.data))
            });
            ready |= changed;
            let names: Vec<_> = events[before..].iter().map(|e| e.1.to_string()).collect();
            let line = format!(
                "render view {id} {:?} (dirty, submitted, hidden)={was:?} -> changed={changed} dirty={} events={names:?}",
                view.pixels, view.dirty
            );
            if TRACED.with(|t| t.replace(line.clone()) != line) {
                log::warn!("TRACE3001 {line} in {:?}", begun.elapsed());
            }
        }
        if ready {
            let _ = device.device.poll(wgpu::PollType::Poll);
        }
        // The round is over: a main thread that waited for it (`asked`)
        // hears of it below, and asks again if a frame is still due.
        for view in views.values() {
            ready |= view.shared.asked.swap(false, Ordering::SeqCst);
        }
        if !events.is_empty() {
            outbox
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .events
                .extend(events);
            ready = true;
        }
        if ready {
            notify(wake);
        }
    }
}

thread_local! {
    static TRACED: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Applies `command`; `true` when it asks for frames.
fn apply(
    views: &mut FxHashMap<NodeId, RenderView>,
    device: Option<&Device>,
    command: Command,
    wake: &Arc<Mutex<Option<Wake>>>,
) -> bool {
    match command {
        Command::Set(id, shared, source) => {
            let view = views.entry(id).or_insert_with(|| RenderView {
                shared,
                source: None,
                props: Vec::new(),
                #[cfg(any(target_vendor = "apple", windows))]
                on_surfaces: false,
                renderer: None,
                made: Instant::now(),
                last_target: None,
                pixels: (0, 0),
                scale: 1.0,
                dirty: true,
                submitted: None,
                #[cfg(target_os = "android")]
                window: None,
            });
            view.source = source;
            // A new renderer is given its props anew.
            view.props.clear();
            view.open(device, wake);
            if view.source.is_some() && view.renderer.is_none() {
                log::warn!("GPU views: view {id}'s renderer is no GPU renderer");
            }
        }
        Command::Props(id, props) => {
            if let Some(view) = views.get_mut(&id) {
                for (name, value) in props {
                    if let Some(renderer) = view.renderer.as_mut() {
                        renderer.set_prop(&name, value.as_ref());
                    }
                    view.keep_prop(name, value.map(Prop::Json));
                }
                view.dirty = true;
                view.update_due();
            }
        }
        Command::Number(id, name, value) => {
            if let Some(view) = views.get_mut(&id) {
                if let Some(renderer) = view.renderer.as_mut() {
                    renderer.set_animated_number(&name, value);
                }
                view.keep_prop(name, Some(Prop::Number(value)));
                view.dirty = true;
                view.update_due();
            }
        }
        Command::Color(id, name, value) => {
            if let Some(view) = views.get_mut(&id) {
                if let Some(renderer) = view.renderer.as_mut() {
                    renderer.set_animated_color(&name, value);
                }
                view.keep_prop(name, Some(Prop::Color(value)));
                view.dirty = true;
                view.update_due();
            }
        }
        Command::Size(id, pixels, scale) => {
            if let Some(view) = views.get_mut(&id) {
                view.pixels = pixels;
                view.scale = scale;
                view.dirty = true;
                view.update_due();
                // Retire collapsed frames even if no visible view requests a render.
                return !has_area(pixels);
            }
        }
        #[cfg(any(target_vendor = "apple", windows))]
        Command::Surfaces(id, on) => {
            if let Some(view) = views.get_mut(&id) {
                view.on_surfaces = on;
                view.shared.frames().target.show_on_surfaces(on);
                view.submitted = None;
                view.dirty = true;
                view.update_due();
            }
        }
        #[cfg(target_os = "android")]
        Command::Window(id, window) => {
            // Not a view (any more), or no device: the window is let go of.
            if let Some(view) = views.get_mut(&id) {
                return show_on_window(view, device, window);
            }
        }
        Command::Remove(id) => {
            if let Some(view) = views.remove(&id) {
                view.shared.waker_gen.fetch_add(1, Ordering::AcqRel);
            }
        }
        Command::Frame(_) => return true,
        // [`run`] looks after each round of commands.
        Command::Lost => {}
    }
    false
}

/// Android: presents `view`'s frames to `window` from now on (`None`: to
/// none). The surface made on the window before goes first, then that
/// window. `true` when it has a window: a frame is rendered into it at once,
/// so a window Android replaced shows the view again without a tick asking.
#[cfg(target_os = "android")]
fn show_on_window(view: &mut RenderView, device: Option<&Device>, window: Option<Window>) -> bool {
    let on = {
        let mut frames = view.shared.frames();
        frames.target.drop_window();
        view.window = None;
        match (window, device) {
            (Some(window), Some(device)) => {
                // SAFETY: `window` keeps the window alive; it is kept in the
                // view until the surface made on it is dropped (above, in
                // `render`, and when the view goes).
                if unsafe {
                    frames
                        .target
                        .show_on_window(&device.instance, window.window)
                } {
                    view.window = Some(window);
                    true
                } else {
                    log::warn!("GPU views: no surface on the view's window; it draws nothing");
                    false
                }
            }
            _ => false,
        }
    };
    view.shared.windowed.store(on, Ordering::Release);
    view.dirty = true;
    view.update_due();
    on
}

/// Renders `view`'s frame if one is due and a destination is free, or
/// clears it when collapsed. Returns whether there is a change to report.
fn render(
    device: &Device,
    format: PixelFormat,
    view: &mut RenderView,
    display: Option<Display>,
    pending_gpu_done: &Arc<AtomicUsize>,
    mut emit: impl FnMut(GpuEvent),
) -> bool {
    if !has_area(view.pixels) {
        if !view.dirty {
            return false;
        }
        let mut frames = view.shared.frames();
        frames.target.clear_frame();
        view.submitted = None;
        let cleared = frames.presentation == Presentation::Frame;
        if cleared {
            frames.presentation = Presentation::ClearPending;
        }
        view.dirty = false;
        return cleared;
    }
    let Some(renderer) = view.renderer.as_mut() else {
        // Clear any stale `external_dirty` left by a race between an old
        // `GpuWaker` and `Command::Set(id, _, None)` so the host clock stops.
        view.shared.external_dirty.store(false, Ordering::Release);
        view.update_due();
        return false;
    };
    if view.shared.hidden.load(Ordering::Acquire) {
        return false;
    }
    if view.shared.external_dirty.swap(false, Ordering::AcqRel) {
        view.dirty = true;
    }
    if !view.dirty && !renderer.animating() {
        return false;
    }
    let (width, height) = view.pixels;
    // Android: only into its window, configured for this size; a window the
    // device cannot present to (any more) is let go of, and the view waits
    // for the next one.
    #[cfg(target_os = "android")]
    {
        let mut shared = view.shared.frames();
        if shared.target.on_window() {
            shared
                .target
                .configure_window(&device.adapter, &device.device, width, height);
        }
        if !shared.target.on_window() {
            drop(shared);
            view.window = None;
            view.shared.windowed.store(false, Ordering::Release);
            return false;
        }
    }
    // A destination, the lock let go while the renderer encodes: the main
    // thread only collects frames done and shows them meanwhile.
    let (destination, target, target_format, lag) = {
        let mut shared = view.shared.frames();
        let lag = shared.lag;
        let frames = &mut shared.target;
        let Some(target_format) = frames.surface_format(&device.device, format, width, height)
        else {
            return false;
        };
        let Some(destination) = frames.destination(&device.device, format, width, height) else {
            return false;
        };
        (
            destination,
            frames.view(destination).clone(),
            target_format,
            lag,
        )
    };
    let mut encoder = device
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nsh GPU view"),
        });
    let mut events = Vec::new();
    let mut parts = GpuFrameParts::new(
        &device.device,
        &device.queue,
        &target,
        target_format,
        (width, height),
        view.scale,
        view.made.elapsed(),
        &mut encoder,
        &mut events,
    );
    if let Some(target) = presentation_target(&mut view.last_target, display, lag) {
        parts = parts.shown_at(target);
    }
    if let Some(display) = display {
        parts = parts.refresh_period(display.period);
    }
    // Only a frame of its own at this size stands for the one asked now: a
    // view cleared as it collapsed shows none. Android presents a window's
    // texture once acquired: a frame there is always drawn.
    if cfg!(not(target_os = "android")) && view.submitted == Some((width, height)) {
        parts = parts.keepable();
    }
    let mut gpu_frame = GpuFrame::new(parts);
    renderer.render(&mut gpu_frame);
    let on_gpu_done = gpu_frame.take_on_gpu_done();
    let kept = gpu_frame.kept();
    // Kept: the frame on screen stays, nothing is submitted, and there is
    // no new frame to collect.
    if !kept {
        let mut shared = view.shared.frames();
        shared.asked = display.map(|d| d.n);
        shared.target.submit(&device.queue, destination, encoder);
        drop(shared);
        view.submitted = Some((width, height));
        if !device.finished.load(Ordering::Acquire) {
            let (finished, lost) = (device.finished.clone(), device.lost.clone());
            device.queue.on_submitted_work_done(move || {
                if !lost.load(Ordering::Acquire) {
                    finished.store(true, Ordering::Release);
                }
            });
        }
        if let Some(guard) = &device.vulkan_guard {
            guard.note_frame_succeeded();
        }
    }
    if !on_gpu_done.is_empty() {
        pending_gpu_done.fetch_add(1, Ordering::AcqRel);
        let pending = Arc::clone(pending_gpu_done);
        device.queue.on_submitted_work_done(move || {
            for cb in on_gpu_done {
                cb();
            }
            pending.fetch_sub(1, Ordering::AcqRel);
        });
    }
    for e in events {
        emit(e);
    }
    view.dirty = false;
    view.update_due();
    !kept
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use nsh_core::geometry::{px, size};

    use super::*;

    /// Clears its frame to a color its prop `red` sets; counts its frames.
    struct Fill {
        red: f64,
        frames: Arc<std::sync::atomic::AtomicU32>,
    }

    impl GpuRenderer for Fill {
        fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
            if name == "red" {
                self.red = value.and_then(JsonValue::as_f64).unwrap_or(0.0);
            }
        }

        fn set_animated_number(&mut self, name: &str, value: f64) {
            if name == "red" {
                self.red = value;
            }
        }

        fn render(&mut self, frame: &mut GpuFrame<'_>) {
            self.frames.fetch_add(1, Ordering::Relaxed);
            let target = frame.target().clone();
            let red = self.red;
            {
                let _pass = frame
                    .encoder()
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: red,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
            }
            frame.emit("drawn", JsonValue::from(red));
        }
    }

    fn fill() -> (GpuSource, Arc<std::sync::atomic::AtomicU32>) {
        let frames = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let counted = frames.clone();
        let source = nsh_gpu::renderer_source(move || Fill {
            red: 0.0,
            frames: counted.clone(),
        });
        (source, frames)
    }

    /// Ticks until a frame of view 1 comes back, or `false` when there is no GPU.
    fn wait_for_frame(views: &mut GpuViews) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            let mut new = false;
            views.tick(|id| new |= id == 1);
            if new {
                return true;
            }
            if views
                .worker
                .as_ref()
                .is_some_and(|w| matches!(w.opened(), Opened::NoGpu))
            {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("no GPU view frame within five seconds");
    }

    /// A frame asked at one display frame and shown at the next took one;
    /// one shown two later took two; a stall counts nothing. However late the
    /// display frame that shows it, it is one display frame.
    #[test]
    fn a_frames_lag_is_the_display_frames_it_took_to_be_shown() {
        let t = Instant::now();
        let period = Duration::from_micros(16_667);
        assert_eq!(Lag::of(4, 5), Some(Lag(1)));
        assert_eq!(Lag::of(4, 6), Some(Lag(2)));
        assert_eq!(Lag::of(4, 13), None);
        assert_eq!(Lag::of(5, 4), None);
        // A second tick in the refresh it was asked at.
        assert_eq!(Lag::of(4, 4), None);
        let display = Display {
            shown: t,
            period,
            n: 0,
        };
        assert_eq!(display.shown_after(Lag(2)), t + period * 2);
    }

    #[test]
    fn shrinking_lag_does_not_reverse_presentation() {
        let t = Instant::now();
        let period = Duration::from_micros(6949);
        let tick = |n: u32| {
            Some(Display {
                shown: t + period * n,
                period,
                n: n.into(),
            })
        };
        let mut last = None;
        assert_eq!(
            presentation_target(&mut last, tick(0), Lag(3)),
            Some(t + period * 3)
        );
        assert_eq!(presentation_target(&mut last, None, Lag(1)), None);
        for n in 1..=3 {
            assert_eq!(
                presentation_target(&mut last, tick(n), Lag(1)),
                Some(t + period * (n + 1).max(3))
            );
        }
    }

    /// When each frame was told it is shown, and for how long.
    type Told = Arc<Mutex<Vec<Option<(Instant, Duration)>>>>;

    /// Draws red, or keeps the frame on screen once `keep` is set; tells
    /// when each frame it drew was to be shown.
    struct Keeper {
        keep: bool,
        shown: Told,
    }

    impl GpuRenderer for Keeper {
        fn set_prop(&mut self, name: &str, value: Option<&JsonValue>) {
            if name == "keep" {
                self.keep = value.and_then(JsonValue::as_bool).unwrap_or(false);
            }
        }

        fn render(&mut self, frame: &mut GpuFrame<'_>) {
            if self.keep && frame.keep() {
                return;
            }
            let told = frame.shown_at().zip(frame.refresh_period());
            self.shown.lock().unwrap().push(told);
            let target = frame.target().clone();
            let _pass = frame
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
        }
    }

    /// A frame asked at a display frame is told when it will be shown (one
    /// display frame on, then as many as frames took to be shown); a frame
    /// kept submits nothing, and the frame shown stays.
    #[test]
    fn a_frame_is_told_when_it_is_shown_and_a_kept_one_shows_nothing_new() {
        let shown = Arc::new(Mutex::new(Vec::new()));
        let told = shown.clone();
        let mut views = GpuViews::new(PixelFormat::Rgba);
        views.set(
            1,
            Some(nsh_gpu::renderer_source(move || Keeper {
                keep: false,
                shown: told.clone(),
            })),
        );
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        let period = Duration::from_millis(16);
        let t0 = Instant::now() + Duration::from_secs(1);
        views.set_display(t0, period);
        views.tick(|_| {});
        // The next display frame is late, and shows it, however many ticks
        // it takes: still one.
        let start = Instant::now();
        loop {
            if views
                .worker
                .as_ref()
                .is_some_and(|w| matches!(w.opened(), Opened::NoGpu))
            {
                return; // No GPU here.
            }
            if views.with_frame(1, |f| f.width).unwrap_or(0) > 0 {
                break;
            }
            views.set_display(t0 + period * 3, period);
            let mut new = false;
            views.tick(|id| new |= id == 1);
            if new {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(5), "no frame");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            shown.lock().unwrap().first(),
            Some(&Some((t0 + period, period)))
        );
        assert_eq!(views.views[&1].shared.frames().lag, Lag(1));
        // Kept: asked again, nothing comes back, and red stays shown.
        views.set_props(1, &[("keep".into(), Some(JsonValue::from(true)))]);
        let before = shown.lock().unwrap().len();
        views.set_display(t0 + period * 4, period);
        views.tick(|_| {});
        std::thread::sleep(Duration::from_millis(50));
        let mut new = false;
        views.tick(|id| new |= id == 1);
        assert!(!new);
        assert_eq!(shown.lock().unwrap().len(), before);
        let first = views.with_frame(1, |f| {
            f.rows().flatten().copied().take(4).collect::<Vec<_>>()
        });
        assert_eq!(first.as_deref(), Some(&[255, 0, 0, 255][..]));
    }

    /// What a device keeps goes once no view was there for a while; a view
    /// that comes back sooner finds the same one, a later one a new one.
    #[test]
    fn the_device_goes_when_no_view_is_left_and_the_next_view_opens_another() {
        fn show(views: &mut GpuViews) -> Option<wgpu::Device> {
            views.set(1, Some(fill().0));
            views.set_size(1, size(px(2.0), px(2.0)), 1.0);
            if !wait_for_frame(views) {
                return None;
            }
            match views.worker.as_ref()?.opened() {
                Opened::Yes(device) => Some(device.device),
                _ => panic!("a frame without a device"),
            }
        }
        let mut views = GpuViews::new(PixelFormat::Rgba);
        views.keep_device = Duration::from_millis(500);
        let Some(first) = show(&mut views) else {
            return; // No GPU here.
        };
        views.remove(1);
        assert_eq!(show(&mut views).as_ref(), Some(&first));

        // Kept for as long as a view is there, drawing or not.
        std::thread::sleep(Duration::from_millis(1000));
        let opened = |views: &GpuViews| views.worker.as_ref().unwrap().opened();
        assert!(matches!(opened(&views), Opened::Yes(d) if d.device == first));

        views.remove(1);
        let start = Instant::now();
        while matches!(opened(&views), Opened::Yes(_)) {
            assert!(start.elapsed() < Duration::from_secs(5), "still open");
            std::thread::sleep(Duration::from_millis(5));
        }
        let second = show(&mut views).expect("a GPU, as before");
        assert_ne!(second, first);
    }

    /// A renderer that keeps its frame whenever it can draws again where no
    /// frame of its own at this size is on screen: a view collapsed and
    /// shown again, one of another size, one given another renderer.
    #[test]
    fn a_frame_is_kept_only_while_one_of_its_size_is_on_screen() {
        let shown = Arc::new(Mutex::new(Vec::new()));
        let source = || {
            let told = shown.clone();
            nsh_gpu::renderer_source(move || Keeper {
                keep: true,
                shown: told.clone(),
            })
        };
        let drawn = || shown.lock().unwrap().len();
        let mut views = GpuViews::new(PixelFormat::Rgba);
        views.set(1, Some(source()));
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            return; // No GPU here.
        }
        assert_eq!(drawn(), 1);

        views.set_size(1, size(px(2.0), px(0.0)), 1.0);
        assert!(wait_for_frame(&mut views), "the clear is told");
        assert_eq!(views.with_frame(1, |f| f.width), Some(0));
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        assert!(wait_for_frame(&mut views), "a frame after the collapse");
        assert_eq!(drawn(), 2);

        views.set_size(1, size(px(4.0), px(4.0)), 1.0);
        assert!(wait_for_frame(&mut views), "a frame of the new size");
        assert_eq!(views.with_frame(1, |f| (f.width, f.height)), Some((4, 4)));
        assert_eq!(drawn(), 3);

        views.set(1, Some(source()));
        assert!(wait_for_frame(&mut views), "the new renderer's frame");
        assert_eq!(drawn(), 4);

        // Nothing of this happened: the frame stays.
        views.set_props(1, &[("keep".into(), Some(JsonValue::from(true)))]);
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(drawn(), 4);
    }

    #[test]
    fn a_view_renders_its_props_on_the_render_thread() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let (source, frames) = fill();
        views.set(1, Some(source));
        views.set_props(1, &[("red".into(), Some(JsonValue::from(1.0)))]);
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            return; // No GPU here.
        }
        let pixels = |views: &GpuViews| {
            views
                .with_frame(1, |f| f.rows().flatten().copied().collect::<Vec<_>>())
                .unwrap()
        };
        let first = pixels(&views);
        assert_eq!(&first[..4], &[255, 0, 0, 255]);
        assert_eq!(first.len(), 2 * 2 * 4);
        let events = views.take_events();
        assert!(
            events
                .iter()
                .any(|(id, name, _)| *id == 1 && &**name == "drawn")
        );
        // Nothing changed: no frame is due, and none is rendered.
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        let drawn = frames.load(Ordering::Relaxed);
        views.tick(|_| {});
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(frames.load(Ordering::Relaxed), drawn);
        // An animated prop renders again.
        views.set_animated(1, "red", AnimatedPropValue::Number(0.0));
        assert!(views.wants_frame());
        assert!(wait_for_frame(&mut views), "a frame");
        assert_eq!(&pixels(&views)[..4], &[0, 0, 0, 255]);
    }

    /// The render thread's device; `None` without a GPU.
    fn device(views: &GpuViews) -> Option<Device> {
        match views.worker.as_ref()?.opened() {
            Opened::Yes(device) => Some(device),
            _ => None,
        }
    }

    /// Ticks until view `id` shows `red`.
    fn wait_for_red(views: &mut GpuViews, id: NodeId, red: f64, what: &str) {
        let want = (red * 255.0).round() as u8;
        let start = Instant::now();
        loop {
            views.tick(|_| {});
            let shown = views
                .with_frame(id, |f| f.pixels.first().copied())
                .flatten();
            if shown == Some(want) {
                return;
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "{what}: view {id} shows {shown:?}, not {want}"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Views go on, with the props they were given, on the device opened in
    /// place of a lost one, whatever they are asked around it.
    #[test]
    fn gpu_views_outlive_a_lost_device() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let (source, _) = fill();
        views.set(1, Some(source));
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            eprintln!("no GPU: skipped");
            return;
        }
        let (source, _) = fill();
        views.set(2, Some(source));
        views.set_size(2, size(px(2.0), px(2.0)), 1.0);
        let mut seed = 0x2545_f491_u32;
        let mut next = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        let mut red = [0.0, 0.0];
        for round in 0..24 {
            // Lost at rest, or with a frame on its way.
            if next(2) == 0 {
                views.tick(|_| {});
            }
            let lost = device(&views).expect("a device");
            lost.device.destroy();
            for _ in 0..next(6) {
                let i = next(2) as usize;
                let id = i as NodeId + 1;
                match next(4) {
                    0 => {
                        red[i] = f64::from(next(5)) / 5.0;
                        views.set_props(id, &[("red".into(), Some(JsonValue::from(red[i])))]);
                    }
                    1 => {
                        red[i] = f64::from(next(5)) / 5.0;
                        views.set_animated(id, "red", AnimatedPropValue::Number(red[i]));
                    }
                    2 => {
                        let side = next(3) as f32 + 1.0;
                        views.set_size(id, size(px(side), px(side)), 1.0);
                    }
                    _ => views.tick(|_| {}),
                }
            }
            // What finds a device lost at rest: a frame asked.
            views.set_props(1, &[("other".into(), Some(JsonValue::from(round)))]);
            for (id, red) in [(1, red[0]), (2, red[1])] {
                wait_for_red(&mut views, id, red, &format!("round {round}"));
            }
            let start = Instant::now();
            // The one it opened finished a frame: only such a one is replaced.
            while device(&views).is_none_or(|d| {
                d.lost.load(Ordering::Acquire) || !d.finished.load(Ordering::Acquire)
            }) {
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "round {round}: no other device was opened"
                );
                views.set_props(1, &[("other".into(), None)]);
                views.tick(|_| {});
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn a_zero_sized_gpu_view_retires_its_surface() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let (source, _) = fill();
        views.set(1, Some(source));
        views.show_on_surfaces(1, true);
        for hidden in [false, true] {
            views.set_size(1, size(px(2.0), px(2.0)), 1.0);
            if !wait_for_frame(&mut views) {
                eprintln!("no GPU: skipped");
                return;
            }
            assert_eq!(
                views.with_surface(1, |s| (s.width(), s.height())),
                Some((2, 2))
            );

            views.set_hidden(1, hidden);
            views.set_size(1, size(px(0.0), px(0.0)), 1.0);
            assert!(views.wants_frame(), "the platform must tick to clear");
            assert!(wait_for_frame(&mut views), "the platform must be notified");
            assert!(views.with_surface(1, |_| ()).is_none());
            assert!(!views.wants_frame(), "the clear was delivered");
        }
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn a_gpu_view_collapsing_during_resize_clears_the_displayed_frame() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let (source, _) = fill();
        views.set(1, Some(source));
        views.show_on_surfaces(1, true);
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            eprintln!("no GPU: skipped");
            return;
        }
        assert_eq!(views.with_surface(1, |s| s.width()), Some(2));

        views.set_size(1, size(px(4.0), px(4.0)), 1.0);
        views.tick(|_| {});
        let start = Instant::now();
        while !views.views[&1].shared.frames().target.pending() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "a resized frame was not submitted"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            views.with_surface(1, |s| (s.width(), s.height())),
            Some((2, 2)),
            "the previous size's surface stays shown while the resized frame is pending"
        );

        views.set_size(1, size(px(0.0), px(0.0)), 1.0);
        assert!(
            views.wants_frame(),
            "the platform must tick to clear the old frame"
        );
        assert!(wait_for_frame(&mut views), "the platform must be notified");
        assert!(views.with_surface(1, |_| ()).is_none());
        assert!(!views.wants_frame(), "the clear was delivered");
    }

    /// A view out of sight with a frame due asks no frame of its own, but
    /// says it waits for sight, so a backend that hears of no view coming
    /// back keeps asking; one in sight wants its frame. No render thread
    /// runs: the views' state alone decides.
    #[test]
    fn a_view_out_of_sight_waits_for_sight() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let view = View {
            pixels: (2, 2),
            scale: 1.0,
            ..View::default()
        };
        view.shared.due.store(true, Ordering::Release);
        #[cfg(target_os = "android")]
        view.shared.windowed.store(true, Ordering::Release);
        views.views.insert(1, view);
        assert!(views.wants_frame() && !views.due_out_of_sight());
        views.set_hidden(1, true);
        assert!(!views.wants_frame(), "out of sight: no frame");
        assert!(views.due_out_of_sight(), "it renders once it shows");
        views.set_hidden(1, false);
        assert!(views.wants_frame() && !views.due_out_of_sight());
        // Nothing due: it waits for nothing.
        views.views[&1].shared.due.store(false, Ordering::Release);
        views.set_hidden(1, true);
        assert!(!views.wants_frame() && !views.due_out_of_sight());
    }

    /// The main thread never waits for the render thread: while that holds a
    /// view's frames (on Android, waiting for the window's next buffer), the
    /// view still wants frames, without its frames being read.
    #[test]
    fn the_main_thread_does_not_wait_for_frames_held_by_the_render_thread() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let view = View {
            pixels: (2, 2),
            scale: 1.0,
            ..View::default()
        };
        let shared = view.shared.clone();
        views.views.insert(1, view);
        let held = shared.frames();
        assert!(views.wants_frame(), "a frame may be on its way");
        drop(held);
        assert!(!views.wants_frame(), "nothing due once let go");
    }

    #[test]
    fn animated_colors_are_argb() {
        let c = argb_color(0x80ff0000);
        assert_eq!((c.r, c.g, c.b), (1.0, 0.0, 0.0));
        assert!((c.a - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn animated_prop_names_are_made_once() {
        let mut names = Names::default();
        let red = names.get("red");
        assert!(
            Arc::ptr_eq(&red, &names.get("red")),
            "the same name is shared"
        );
        let green = names.get("green");
        assert_eq!(&*green, "green");
        assert!(!Arc::ptr_eq(&red, &green));
        assert_eq!(names.0.len(), 2);
        // Made-up names do not pile up: a full table starts over.
        for i in 0..Names::MAX {
            names.get(&format!("p{i}"));
        }
        assert!(names.0.len() <= Names::MAX);
        assert!(
            !names.0.iter().any(|n| Arc::ptr_eq(n, &red)),
            "red was let go"
        );
        assert_eq!(&*names.get("red"), "red");
    }

    #[test]
    fn a_view_shares_its_animated_prop_names() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        views.set(1, None);
        views.set_animated(1, "red", AnimatedPropValue::Number(0.5));
        views.set_animated(1, "red", AnimatedPropValue::Number(0.6));
        views.set_animated(1, "green", AnimatedPropValue::Color(0xff00ff00));
        assert_eq!(views.views[&1].names.0.len(), 2);
        let red = views.views[&1].names.0[0].clone();
        views.set_animated(1, "red", AnimatedPropValue::Number(0.7));
        assert!(Arc::ptr_eq(&red, &views.views[&1].names.0[0]));
        // A view that is not there makes no name.
        views.set_animated(2, "red", AnimatedPropValue::Number(0.5));
        assert!(!views.has(2));
        views.remove(1);
        assert!(!views.has(1));
    }

    /// An animated prop's name per change, made each time (before) and
    /// made once per view (after): `cargo test --release -p nsh-engine
    /// --features shader --lib bench_animated_prop_names -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_animated_prop_names() {
        use std::hint::black_box;
        const CHANGES: usize = 1_000_000;
        let props = ["progress", "hue", "zoom"];
        let start = Instant::now();
        for i in 0..CHANGES {
            let name: Arc<str> = black_box(props[i % props.len()]).into();
            black_box(name);
        }
        let before = start.elapsed();
        let mut names = Names::default();
        let start = Instant::now();
        for i in 0..CHANGES {
            black_box(names.get(black_box(props[i % props.len()])));
        }
        let after = start.elapsed();
        let each = |d: Duration| d.as_secs_f64() * 1e9 / CHANGES as f64;
        eprintln!(
            "animated prop names, {CHANGES} changes: before {:.1} ns, after {:.1} ns a change",
            each(before),
            each(after)
        );
    }

    #[test]
    fn frames_are_at_most_max_side_pixels() {
        let ((w, h), scale) = pixels(size(px(8192.0), px(100.0)), 2.0);
        assert_eq!((w, h), (MAX_SIDE, 50));
        assert!((scale - 0.5).abs() < 1e-6);
        assert_eq!(pixels(size(px(0.0), px(10.0)), 2.0).0, (0, 0));
    }

    /// Renderer with `animating() == false` that hands out its [`GpuWaker`]
    /// and records both render counts and [`GpuFrame::on_gpu_done`] calls.
    struct Wakeable {
        waker_slot: Arc<Mutex<Option<GpuWaker>>>,
        frames: Arc<std::sync::atomic::AtomicU32>,
        gpu_done: Arc<std::sync::atomic::AtomicU32>,
    }

    impl GpuRenderer for Wakeable {
        fn prepare(&mut self, cx: &GpuContext<'_>) {
            *self
                .waker_slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(cx.waker());
        }

        fn render(&mut self, frame: &mut GpuFrame<'_>) {
            self.frames.fetch_add(1, Ordering::Relaxed);
            let gpu_done = Arc::clone(&self.gpu_done);
            frame.on_gpu_done(move || {
                gpu_done.fetch_add(1, Ordering::Release);
            });
            let target = frame.target().clone();
            let _pass = frame
                .encoder()
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
        }
    }

    struct WakeableHandles {
        source: GpuSource,
        waker: Arc<Mutex<Option<GpuWaker>>>,
        frames: Arc<std::sync::atomic::AtomicU32>,
        gpu_done: Arc<std::sync::atomic::AtomicU32>,
    }

    fn wakeable() -> WakeableHandles {
        let waker = Arc::new(Mutex::new(None));
        let frames = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let gpu_done = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let ws = Arc::clone(&waker);
        let fr = Arc::clone(&frames);
        let done = Arc::clone(&gpu_done);
        let source = nsh_gpu::renderer_source(move || Wakeable {
            waker_slot: Arc::clone(&ws),
            frames: Arc::clone(&fr),
            gpu_done: Arc::clone(&done),
        });
        WakeableHandles {
            source,
            waker,
            frames,
            gpu_done,
        }
    }

    #[test]
    fn waker_renders_one_frame_and_runs_on_gpu_done_without_main_poll() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let wakes = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let w_cb = Arc::clone(&wakes);
        views.on_ready(move || {
            w_cb.fetch_add(1, Ordering::Relaxed);
        });
        let WakeableHandles {
            source,
            waker: waker_slot,
            frames,
            gpu_done,
        } = wakeable();
        views.set(1, Some(source));
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            return; // No GPU here.
        }
        // Drain until idle.
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        let waker = waker_slot
            .lock()
            .unwrap()
            .clone()
            .expect("prepare received a GpuWaker");

        let frames_before = frames.load(Ordering::Relaxed);
        let wakes_before = wakes.load(Ordering::Relaxed);
        assert!(!views.wants_frame());

        // Multiple external wakes before a render coalesce into one host wake-up.
        let external = waker.clone();
        std::thread::spawn(move || {
            external.wake();
            external.wake();
            external.wake();
        })
        .join()
        .unwrap();
        assert_eq!(wakes.load(Ordering::Relaxed), wakes_before + 1);
        assert!(views.wants_frame());
        assert!(wait_for_frame(&mut views), "woken frame rendered");
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(frames.load(Ordering::Relaxed), frames_before + 1);

        // Even with NO further main-thread tick(), the render thread polls
        // until `on_gpu_done` fires.
        let start = Instant::now();
        while gpu_done.load(Ordering::Acquire) < frames_before + 1 {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "on_gpu_done callback did not fire while main thread was idle"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(gpu_done.load(Ordering::Acquire), frames_before + 1);

        // Waking while hidden notifies the host (needed by backends like
        // Android that poll while `due_out_of_sight()`) and defers rendering
        // until the view is shown again.
        views.set_hidden(1, true);
        let wakes_hidden = wakes.load(Ordering::Relaxed);
        waker.wake();
        assert_eq!(wakes.load(Ordering::Relaxed), wakes_hidden + 1);
        assert!(!views.wants_frame());
        assert!(views.due_out_of_sight());
        views.tick(|_| {});
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(frames.load(Ordering::Relaxed), frames_before + 1);

        views.set_hidden(1, false);
        assert!(views.wants_frame());
        assert!(
            wait_for_frame(&mut views),
            "deferred frame renders once shown"
        );
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(frames.load(Ordering::Relaxed), frames_before + 2);

        // Replacing the renderer invalidates the old waker immediately.
        let WakeableHandles {
            source: source2,
            waker: waker_slot2,
            ..
        } = wakeable();
        views.set(1, Some(source2));
        assert!(wait_for_frame(&mut views), "replacement renderer drew");
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        let wakes_after_replace = wakes.load(Ordering::Relaxed);
        waker.wake();
        assert_eq!(wakes.load(Ordering::Relaxed), wakes_after_replace);
        assert!(!views.wants_frame());

        // Removing the view invalidates the active waker too.
        let waker2 = waker_slot2
            .lock()
            .unwrap()
            .clone()
            .expect("replacement renderer received a GpuWaker");
        let wakes_after_remove = wakes.load(Ordering::Relaxed);
        views.remove(1);
        waker2.wake();
        assert_eq!(wakes.load(Ordering::Relaxed), wakes_after_remove);
        assert!(!views.wants_frame());
    }

    /// A renderer that does not animate and holds each frame until let go.
    struct Held {
        go: Arc<(Mutex<u32>, std::sync::Condvar)>,
        waker: Arc<Mutex<Option<GpuWaker>>>,
    }

    impl GpuRenderer for Held {
        fn prepare(&mut self, cx: &GpuContext<'_>) {
            *self.waker.lock().unwrap() = Some(cx.waker());
        }

        fn render(&mut self, _: &mut GpuFrame<'_>) {
            let (lock, cvar) = &*self.go;
            let mut left = lock.lock().unwrap();
            while *left == 0 {
                left = cvar.wait(left).unwrap();
            }
            *left -= 1;
        }
    }

    #[test]
    fn a_frame_asked_of_a_still_renderer_needs_no_ticks_until_its_round_ends() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let wakes = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let w = Arc::clone(&wakes);
        views.on_ready(move || {
            w.fetch_add(1, Ordering::SeqCst);
        });
        let go = Arc::new((Mutex::new(1), std::sync::Condvar::new()));
        let waker = Arc::new(Mutex::new(None));
        let (g, ws) = (Arc::clone(&go), Arc::clone(&waker));
        views.set(
            1,
            Some(nsh_gpu::renderer_source(move || Held {
                go: Arc::clone(&g),
                waker: Arc::clone(&ws),
            })),
        );
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            return; // No GPU here.
        }
        let start = Instant::now();
        while views.wants_frame() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the first frame never settled"
            );
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        // Woken, it wants a tick, which asks the render thread for the frame.
        let waker = waker.lock().unwrap().clone().expect("a waker");
        waker.wake();
        assert!(views.wants_frame());
        views.tick(|_| {});
        // The renderer holds the frame: no display frame is wanted meanwhile,
        // a frame on the GPU aside.
        std::thread::sleep(Duration::from_millis(20));
        assert!(!views.wants_frame() || views.waits_on_gpu());
        let before = wakes.load(Ordering::SeqCst);
        // Let go, the round ends and the main thread hears of it.
        {
            let (lock, cvar) = &*go;
            *lock.lock().unwrap() += 1;
            cvar.notify_all();
        }
        let start = Instant::now();
        while wakes.load(Ordering::SeqCst) == before {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "no wake when the round ended"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(wait_for_frame(&mut views), "the frame comes back");
    }

    #[test]
    fn concurrent_external_wakes_never_lose_a_frame() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let WakeableHandles {
            source,
            waker: waker_slot,
            frames,
            ..
        } = wakeable();
        views.set(1, Some(source));
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            return; // No GPU here.
        }
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(1));
        }
        let waker = waker_slot
            .lock()
            .unwrap()
            .clone()
            .expect("prepare received a GpuWaker");

        // Hammer `waker.wake()` concurrently with ticks, then verify that a
        // final wake after the producer settles is never lost (M1 race).
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let w_bg = waker.clone();
        let handle = std::thread::spawn(move || {
            for _ in 0..200 {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                w_bg.wake();
                std::thread::sleep(Duration::from_micros(200));
            }
        });
        let t0 = Instant::now();
        while !handle.is_finished() && t0.elapsed() < Duration::from_secs(3) {
            if views.wants_frame() {
                views.tick(|_| {});
            }
            std::thread::sleep(Duration::from_micros(300));
        }
        stop.store(true, Ordering::Relaxed);
        handle.join().unwrap();

        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(1));
        }
        let settled = frames.load(Ordering::Relaxed);
        waker.wake();
        assert!(views.wants_frame(), "final wake must not be lost");
        assert!(wait_for_frame(&mut views));
        assert!(frames.load(Ordering::Relaxed) > settled);
    }

    #[test]
    fn ticking_gated_dekker_handshake_never_drops_concurrent_wakes() {
        let mut views = GpuViews::new(PixelFormat::Rgba);
        let ticking = Arc::new(AtomicBool::new(false));
        let woken = Arc::new(AtomicBool::new(false));
        let t_cb = Arc::clone(&ticking);
        let w_cb = Arc::clone(&woken);
        views.on_ready(move || {
            if !t_cb.load(Ordering::SeqCst) {
                w_cb.store(true, Ordering::SeqCst);
            }
        });
        let WakeableHandles {
            source,
            waker: waker_slot,
            frames,
            ..
        } = wakeable();
        views.set(1, Some(source));
        views.set_size(1, size(px(2.0), px(2.0)), 1.0);
        if !wait_for_frame(&mut views) {
            return; // No GPU here.
        }
        while views.wants_frame() {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(1));
        }
        let waker = waker_slot
            .lock()
            .unwrap()
            .clone()
            .expect("prepare received a GpuWaker");

        // Simulate a host whose display link gates `on_ready` via `ticking`
        // and uses the Dekker trailing re-check when stopping, while a
        // producer thread fires bursts of wakes across start/stop boundaries.
        let target_bursts = 30u32;
        let last_seq = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let producer_seq = Arc::clone(&last_seq);
        let w_prod = waker.clone();
        let producer = std::thread::spawn(move || {
            for seq in 1..=target_bursts {
                producer_seq.store(seq, Ordering::SeqCst);
                w_prod.wake();
                std::thread::sleep(Duration::from_millis(2));
            }
        });

        let mut observed_after_done = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if woken.swap(false, Ordering::SeqCst) {
                ticking.store(true, Ordering::SeqCst);
                loop {
                    views.tick(|_| {});
                    if !views.wants_frame() {
                        ticking.store(false, Ordering::SeqCst);
                        if views.wants_frame() {
                            ticking.store(true, Ordering::SeqCst);
                            continue;
                        }
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(500));
                }
            }
            if producer.is_finished()
                && last_seq.load(Ordering::SeqCst) == target_bursts
                && !views.wants_frame()
                && !woken.load(Ordering::SeqCst)
            {
                observed_after_done = true;
                break;
            }
            std::thread::sleep(Duration::from_micros(300));
        }
        producer.join().unwrap();
        assert!(
            observed_after_done,
            "a wake was lost across the ticking gate"
        );
        assert!(frames.load(Ordering::Relaxed) >= 2);

        // Clearing the renderer (`Set(id, None)`) must settle to idle even if
        // `external_dirty` was set concurrently (B3 regression check).
        views.set(1, None);
        waker.wake();
        let settle = Instant::now() + Duration::from_secs(2);
        while views.wants_frame() && Instant::now() < settle {
            views.tick(|_| {});
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            !views.wants_frame(),
            "cleared renderer must not spin display link"
        );
    }

    #[test]
    fn on_gpu_done_keeps_polling_past_long_submissions_until_done_or_device_lost() {
        // 1. Long submission completing after 120 poll timeouts (well past the
        // old 64-poll / ~2 s cutoff): must keep polling until `pending` hits 0,
        // then block cleanly on `rx.recv()` until the next command arrives.
        let (tx, rx) = mpsc::channel();
        let pending = Arc::new(AtomicUsize::new(1));
        let lost = Arc::new(AtomicBool::new(false));
        let polls = Arc::new(AtomicUsize::new(0));

        let p_bg = Arc::clone(&pending);
        let l_bg = Arc::clone(&lost);
        let polls_bg = Arc::clone(&polls);
        let worker = std::thread::spawn(move || {
            let mut backoff = 1;
            recv_next_command(&rx, &p_bg, Some(&l_bg), &mut backoff, 1, None, || {
                let n = polls_bg.fetch_add(1, Ordering::AcqRel) + 1;
                if n == 120 {
                    p_bg.fetch_sub(1, Ordering::AcqRel);
                }
            })
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while pending.load(Ordering::Acquire) > 0 {
            assert!(
                Instant::now() < deadline,
                "polling stopped prematurely before 120th poll"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(polls.load(Ordering::Acquire), 120);
        // Once drained, no further polls should happen while idle.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(polls.load(Ordering::Acquire), 120);
        tx.send(Command::Frame(None)).unwrap();
        assert!(matches!(worker.join().unwrap(), Ok(Command::Frame(None))));

        // 2. Device lost while a callback is still pending: polling stops
        // immediately instead of spinning forever.
        let (tx2, rx2) = mpsc::channel();
        let pending2 = Arc::new(AtomicUsize::new(1));
        let lost2 = Arc::new(AtomicBool::new(false));
        let polls2 = Arc::new(AtomicUsize::new(0));
        let p2 = Arc::clone(&pending2);
        let l2 = Arc::clone(&lost2);
        let polls2_bg = Arc::clone(&polls2);
        let worker2 = std::thread::spawn(move || {
            let mut backoff = 1;
            recv_next_command(&rx2, &p2, Some(&l2), &mut backoff, 1, None, || {
                let n = polls2_bg.fetch_add(1, Ordering::AcqRel) + 1;
                if n == 5 {
                    l2.store(true, Ordering::Release);
                }
            })
        });
        let deadline2 = Instant::now() + Duration::from_secs(5);
        while !lost2.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline2);
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(polls2.load(Ordering::Acquire), 5);
        drop(tx2);
        assert_eq!(worker2.join().unwrap().err(), Some(Ended::Gone));
    }

    /// Release benchmark for `GpuViews` hot path (`wants_frame` + `tick`),
    /// frame time with vs without `on_gpu_done`, and idle CPU (`animating()==true`
    /// vs 30 Hz `GpuWaker` vs paused idle):
    /// `cargo test --release -p nsh-engine --features shader --lib bench_gpu_views_waker_and_on_gpu_done -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn bench_gpu_views_waker_and_on_gpu_done() {
        use std::hint::black_box;

        #[cfg(unix)]
        fn thread_and_proc_cpu_ms() -> f64 {
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
            let u = ru.ru_utime.tv_sec as f64 * 1e3 + ru.ru_utime.tv_usec as f64 / 1e3;
            let s = ru.ru_stime.tv_sec as f64 * 1e3 + ru.ru_stime.tv_usec as f64 / 1e3;
            u + s
        }
        #[cfg(not(unix))]
        fn thread_and_proc_cpu_ms() -> f64 {
            0.0
        }

        struct BenchRenderer {
            animating: bool,
            with_done: bool,
            frames: Arc<std::sync::atomic::AtomicU32>,
            done_count: Arc<std::sync::atomic::AtomicU32>,
            waker_slot: Arc<Mutex<Option<GpuWaker>>>,
        }
        impl GpuRenderer for BenchRenderer {
            fn prepare(&mut self, cx: &GpuContext<'_>) {
                *self.waker_slot.lock().unwrap() = Some(cx.waker());
            }
            fn animating(&self) -> bool {
                self.animating
            }
            fn render(&mut self, frame: &mut GpuFrame<'_>) {
                self.frames.fetch_add(1, Ordering::Relaxed);
                if self.with_done {
                    let c = Arc::clone(&self.done_count);
                    frame.on_gpu_done(move || {
                        c.fetch_add(1, Ordering::Release);
                    });
                }
                let target = frame.target().clone();
                let _pass = frame
                    .encoder()
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::GREEN),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
            }
        }

        fn measure_frames(with_done: bool, count: u32) {
            let mut views = GpuViews::new(PixelFormat::Rgba);
            let frames = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let done_count = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let waker_slot = Arc::new(Mutex::new(None));
            let fr = Arc::clone(&frames);
            let dc = Arc::clone(&done_count);
            let ws = Arc::clone(&waker_slot);
            views.set(
                1,
                Some(nsh_gpu::renderer_source(move || BenchRenderer {
                    animating: false,
                    with_done,
                    frames: Arc::clone(&fr),
                    done_count: Arc::clone(&dc),
                    waker_slot: Arc::clone(&ws),
                })),
            );
            views.set_size(1, size(px(640.0), px(360.0)), 1.0);
            if !wait_for_frame(&mut views) {
                return;
            }
            while views.wants_frame() {
                views.tick(|_| {});
            }
            let waker = waker_slot.lock().unwrap().clone().unwrap();

            // 1. Frame time (120 rendered frames at 640x360).
            let t0 = Instant::now();
            for _ in 0..count {
                waker.wake();
                assert!(wait_for_frame(&mut views));
            }
            let elapsed = t0.elapsed();
            if with_done {
                let d0 = Instant::now();
                while done_count.load(Ordering::Acquire) < count + 1 {
                    assert!(d0.elapsed() < Duration::from_secs(5));
                    std::thread::sleep(Duration::from_micros(500));
                }
            }
            while views.wants_frame() {
                views.tick(|_| {});
            }

            // 2. Idle hot-path `wants_frame()` cost (100k calls).
            let wf_start = Instant::now();
            for _ in 0..100_000 {
                black_box(views.wants_frame());
            }
            let wf_ns = wf_start.elapsed().as_secs_f64() * 1e9 / 100_000.0;

            // 3. Paused idle CPU over 500 ms wall time (after any callbacks drained).
            let cpu0 = thread_and_proc_cpu_ms();
            std::thread::sleep(Duration::from_millis(500));
            let idle_cpu_ms = thread_and_proc_cpu_ms() - cpu0;

            eprintln!(
                "[frame_bench] with_on_gpu_done={with_done}: {count} frames (640x360) in {:.2} ms ({:.3} ms/frame) | wants_frame={:.1} ns | idle_cpu_500ms={:.2} ms ({:.2}% CPU) | callbacks={}",
                elapsed.as_secs_f64() * 1e3,
                elapsed.as_secs_f64() * 1e3 / f64::from(count),
                wf_ns,
                idle_cpu_ms,
                (idle_cpu_ms / 500.0) * 100.0,
                done_count.load(Ordering::Acquire),
            );
        }

        // 4. Compare 1 s of simulated 120 Hz `animating()==true` (before) vs 30 Hz `GpuWaker` (after).
        fn measure_cadence(animating: bool, with_done: bool, label: &str) {
            let mut views = GpuViews::new(PixelFormat::Rgba);
            let frames = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let done_count = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let waker_slot = Arc::new(Mutex::new(None));
            let fr = Arc::clone(&frames);
            let dc = Arc::clone(&done_count);
            let ws = Arc::clone(&waker_slot);
            views.set(
                1,
                Some(nsh_gpu::renderer_source(move || BenchRenderer {
                    animating,
                    with_done,
                    frames: Arc::clone(&fr),
                    done_count: Arc::clone(&dc),
                    waker_slot: Arc::clone(&ws),
                })),
            );
            views.set_size(1, size(px(640.0), px(360.0)), 1.0);
            if !wait_for_frame(&mut views) {
                return;
            }
            let waker = waker_slot.lock().unwrap().clone().unwrap();
            let start_frames = frames.load(Ordering::Relaxed);
            let cpu0 = thread_and_proc_cpu_ms();
            let wall0 = Instant::now();
            // Simulate 120 display ticks (1.0 s at 120 Hz); external producer wakes every 4th tick (30 Hz).
            for tick in 0..120u32 {
                if !animating && tick % 4 == 0 {
                    waker.wake();
                }
                if views.wants_frame() {
                    views.tick(|_| {});
                }
                let next = wall0 + Duration::from_micros(u64::from(tick + 1) * 8_333);
                let now = Instant::now();
                if next > now {
                    std::thread::sleep(next - now);
                }
            }
            let wall_ms = wall0.elapsed().as_secs_f64() * 1e3;
            let cpu_ms = thread_and_proc_cpu_ms() - cpu0;
            let rendered = frames.load(Ordering::Relaxed) - start_frames;
            eprintln!(
                "[cadence] {label}: rendered={rendered} frames in {wall_ms:.1} ms | cpu={cpu_ms:.2} ms ({:.2}% of 1 core)",
                (cpu_ms / wall_ms) * 100.0,
            );
        }

        measure_frames(false, 120);
        measure_frames(true, 120);
        measure_cadence(true, false, "before: animating=true @ 120Hz");
        measure_cadence(false, false, "after: GpuWaker @ 30Hz (no on_gpu_done)");
        measure_cadence(false, true, "after: GpuWaker @ 30Hz (with on_gpu_done)");
    }
}
