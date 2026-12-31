//! Windows: a shader view's frames on textures Direct2D draws as they are
//! ([`ShaderView::show_on_surfaces`]), the sibling of Apple's IOSurfaces
//! (`shader_surfaces.rs`).
//!
//! Read back, a frame crosses the bus twice: copied out of the GPU into a
//! mapped buffer, then on the main thread into a Direct2D bitmap, which
//! uploads it again. Here the GPU renders into a Direct3D 12 texture shared
//! with the backend's Direct3D 11 device, which Direct2D draws as a bitmap
//! of its own (`CreateBitmapFromDxgiSurface`): no pixel leaves the GPU. The
//! renderer must be on the backend's adapter, on Direct3D 12 or, for a GPU
//! view, on Vulkan ([`FromVulkan`]).
//!
//! A view keeps up to [`SLOTS`] textures of its frame's size, made as they
//! are needed. A frame is rendered into one that is neither shown nor read
//! by a frame of the backend's device still on its way: each time the
//! backend draws the texture shown ([`Surfaces::shown`]) it gets a value to
//! signal on the view's shared fence once that frame is submitted, and a
//! texture is free once the fence passed the value of the last frame that
//! drew it. A frame is ready once the GPU finished the work submitted with
//! it, and shows from the next [`Surfaces::collect`]; the one it replaces
//! goes back to the pool. With all of them busy the frame is skipped, as a
//! read-back one is when both buffers are on their way.
//!
//! The textures allow simultaneous access: the two devices never use one
//! at the same time (the fence and the frames' states keep them apart), so
//! neither waits for the other. wgpu moves a texture between states on its
//! own device (render target, copy source); the window's device does not.
//!
//! Vulkan has no such textures to give: there they and the fence are a
//! Direct3D 11 device's of the view's own, on the same adapter, which Vulkan
//! imports (`VK_KHR_external_memory_win32`). An image others use belongs to
//! them until it is taken back: each frame starts by taking its texture from
//! the outside and ends by giving it there ([`Slot::hand_over`]), which also
//! puts its pixels in a form every driver of the adapter reads.
//!
//! [`ShaderView::show_on_surfaces`]: crate::shader::ShaderView::show_on_surfaces

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU8, AtomicU64, Ordering},
};

use ash::vk;
use windows::{
    Win32::{
        Foundation::{CloseHandle, GENERIC_ALL, HANDLE, HMODULE, LUID},
        Graphics::{
            Direct3D::D3D_DRIVER_TYPE_UNKNOWN,
            Direct3D11::{
                D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS,
                D3D11_FENCE_FLAG_SHARED, D3D11_RESOURCE_MISC_SHARED,
                D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC,
                D3D11_USAGE_DEFAULT, D3D11CreateDevice, ID3D11Device, ID3D11Device5, ID3D11Fence,
                ID3D11Texture2D,
            },
            Direct3D12::{
                D3D12_FENCE_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_PROPERTIES,
                D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_STATE_COMMON,
                D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Device, ID3D12Fence, ID3D12Resource,
            },
            Dxgi::{
                Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC},
                CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory4, IDXGIResource1,
            },
        },
    },
    core::Interface,
};

use crate::shader_frame::SharedTexture;

/// The format of the textures: Direct2D's premultiplied BGRA.
pub(crate) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;

/// The textures of a view: the one shown, one being rendered, and one the
/// backend's device may still read.
const SLOTS: usize = 3;

/// Where a texture is.
mod state {
    /// Free (once the backend's device is done with it).
    pub(super) const IDLE: u8 = 0;
    /// The GPU renders a frame into it.
    pub(super) const RENDERING: u8 = 1;
    /// Its frame is done, not shown yet.
    pub(super) const DONE: u8 = 2;
    /// Its frame shows.
    pub(super) const SHOWN: u8 = 3;
}

/// A view's fence, shared with the backend's device by a handle: the
/// backend signals it after each frame that drew one of the view's
/// textures.
struct Fence {
    fence: RawFence,
    handle: HANDLE,
    /// The value the backend signals after the next frame that draws.
    next: AtomicU64,
}

/// A fence of the device that makes the textures.
enum RawFence {
    D3d12(ID3D12Fence),
    D3d11(ID3D11Fence),
}

impl Fence {
    fn new(raw: &Raw) -> Option<Fence> {
        let made = match raw {
            // SAFETY: a fence of the live device, starting at zero, and a
            // handle to it, which `Drop` closes.
            Raw::D3d12(raw) => unsafe {
                raw.CreateFence(0, D3D12_FENCE_FLAG_SHARED)
                    .and_then(|fence: ID3D12Fence| {
                        let handle = raw.CreateSharedHandle(&fence, None, GENERIC_ALL.0, None)?;
                        Ok((RawFence::D3d12(fence), handle))
                    })
            },
            // SAFETY: as above.
            Raw::Vulkan(d3d) => unsafe {
                let mut fence: Option<ID3D11Fence> = None;
                d3d.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence)
                    .and_then(|()| {
                        let fence = fence.ok_or_else(windows::core::Error::empty)?;
                        let handle = fence.CreateSharedHandle(None, GENERIC_ALL.0, None)?;
                        Ok((RawFence::D3d11(fence), handle))
                    })
            },
        };
        let (fence, handle) = made
            .inspect_err(|e| log::debug!("shaders: no shared fence ({e})"))
            .ok()?;
        Some(Fence {
            fence,
            handle,
            next: AtomicU64::new(1),
        })
    }

    /// The value it last passed.
    fn completed(&self) -> u64 {
        // SAFETY: a plain query on the live fence.
        unsafe {
            match &self.fence {
                RawFence::D3d12(fence) => fence.GetCompletedValue(),
                RawFence::D3d11(fence) => fence.GetCompletedValue(),
            }
        }
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        // SAFETY: the handle this fence made, closed once.
        let _ = unsafe { CloseHandle(self.handle) };
    }
}

/// The adapter of `device`'s Direct3D 12 device; `None` on another API.
#[cfg(test)]
pub(crate) fn adapter_luid(device: &wgpu::Device) -> Option<windows_sys::Win32::Foundation::LUID> {
    let raw = raw_device(device)?;
    // SAFETY: a plain query on the live device.
    let luid = unsafe { raw.GetAdapterLuid() };
    Some(windows_sys::Win32::Foundation::LUID {
        LowPart: luid.LowPart,
        HighPart: luid.HighPart,
    })
}

fn raw_device(device: &wgpu::Device) -> Option<ID3D12Device> {
    // SAFETY: the raw device is only used to make objects of its own, which
    // wgpu does not track, and textures handed to wgpu.
    let hal = unsafe { device.as_hal::<wgpu::hal::api::Dx12>() }?;
    Some(hal.raw_device().clone())
}

/// The device that makes a view's textures and fence.
enum Raw {
    /// wgpu's own.
    D3d12(ID3D12Device),
    /// A Direct3D 11 one on the adapter of wgpu's Vulkan device.
    Vulkan(ID3D11Device5),
}

/// Lets a view's textures be made where wgpu is on Vulkan. Keeps the Direct3D
/// 11 device that makes them, opened with the first, for every size of the
/// view (`None`: it cannot be had).
#[derive(Clone, Default)]
pub(crate) struct FromVulkan(Arc<OnceLock<Option<ID3D11Device5>>>);

impl FromVulkan {
    fn device(&self, vulkan: &wgpu::Device) -> Option<ID3D11Device5> {
        self.0
            .get_or_init(|| {
                // SAFETY: only read for what it is.
                let luid = unsafe {
                    let hal = vulkan.as_hal::<wgpu::hal::api::Vulkan>()?;
                    hal.enabled_device_extensions()
                        .contains(&ash::khr::external_memory_win32::NAME)
                        .then_some(())?;
                    vulkan_luid(
                        hal.shared_instance().raw_instance(),
                        hal.raw_physical_device(),
                    )?
                };
                d3d11_on(luid)
                    .inspect_err(|e| {
                        log::debug!("shaders: no Direct3D 11 device for Vulkan's adapter ({e})");
                    })
                    .ok()
            })
            .clone()
    }
}

/// The adapter Direct3D gives `device`.
fn vulkan_luid(instance: &ash::Instance, device: vk::PhysicalDevice) -> Option<LUID> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: a plain query on the live instance's device.
    unsafe { instance.get_physical_device_properties2(device, &mut properties) };
    let [a, b, c, d, e, f, g, h] = id.device_luid;
    (id.device_luid_valid == vk::TRUE).then_some(LUID {
        LowPart: u32::from_le_bytes([a, b, c, d]),
        HighPart: i32::from_le_bytes([e, f, g, h]),
    })
}

/// A Direct3D 11 device that only makes what others use.
fn d3d11_on(luid: LUID) -> windows::core::Result<ID3D11Device5> {
    // SAFETY: plain creation; the adapter is the factory's, the device is
    // written to a local.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(luid)?;
        let mut device: Option<ID3D11Device> = None;
        D3D11CreateDevice(
            &adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            // It draws nothing: the driver's worker threads would only idle.
            D3D11_CREATE_DEVICE_BGRA_SUPPORT
                | D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS,
            None,
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            None,
        )?;
        device.ok_or_else(windows::core::Error::empty)?.cast()
    }
}

/// `instance`'s Vulkan adapter that is the one a window's Direct3D 11 device
/// is on (DXGI's first), whose device can share textures with it.
pub(crate) fn vulkan_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    // SAFETY: plain creation and queries.
    let window = unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        factory.EnumAdapters1(0).ok()?.GetDesc1().ok()?.AdapterLuid
    };
    pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        .into_iter()
        .find(|adapter| {
            // SAFETY: only read for what it is.
            let Some(hal) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
                return false;
            };
            let luid = vulkan_luid(
                hal.shared_instance().raw_instance(),
                hal.raw_physical_device(),
            );
            luid == Some(window)
                && hal
                    .physical_device_capabilities()
                    .supports_extension(ash::khr::external_memory_win32::NAME)
        })
}

struct Slot {
    handle: HANDLE,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    state: Arc<AtomicU8>,
    /// The frame's number.
    serial: u64,
    /// The fence value of the last frame of the backend that drew it.
    released: AtomicU64,
    /// Vulkan's device, which takes the texture from the outside and gives it
    /// back around each frame (`None`: Direct3D 12's needs neither).
    vulkan: Option<wgpu::Device>,
}

/// One side of a frame on a texture of Vulkan's ([`Slot::hand_over`]).
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Take,
    Give,
}

impl Slot {
    /// Commands that take the texture from the outside, before a frame draws
    /// into it, or give it there, after. wgpu knows nothing of either: it
    /// finds and leaves the texture as a render target.
    fn hand_over(&self, device: &wgpu::Device, side: Side) -> Option<wgpu::CommandBuffer> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nsh shader surface"),
        });
        // SAFETY: the barrier is recorded into the open encoder, on the live
        // texture of the same device, whose layout is the one named: what
        // wgpu keeps a render target in, or what the other side left it in.
        unsafe {
            let hal = device.as_hal::<wgpu::hal::api::Vulkan>()?;
            let image = self
                .texture
                .as_hal::<wgpu::hal::api::Vulkan>()?
                .raw_handle();
            let ours = (
                hal.queue_family_index(),
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            );
            let outside = (
                vk::QUEUE_FAMILY_EXTERNAL,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::empty(),
            );
            let (from, to, stages) = match side {
                Side::Take => (
                    outside,
                    (ours.0, ours.1, ours.2),
                    (vk::PipelineStageFlags::TOP_OF_PIPE, ours.3),
                ),
                Side::Give => (
                    (ours.0, ours.1, vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                    outside,
                    (ours.3, vk::PipelineStageFlags::BOTTOM_OF_PIPE),
                ),
            };
            let barrier = vk::ImageMemoryBarrier::default()
                .image(image)
                .src_queue_family_index(from.0)
                .dst_queue_family_index(to.0)
                .old_layout(from.1)
                .new_layout(to.1)
                .src_access_mask(from.2)
                .dst_access_mask(to.2)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            encoder.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|encoder| {
                let commands = encoder?.raw_handle();
                hal.raw_device().cmd_pipeline_barrier(
                    commands,
                    stages.0,
                    stages.1,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
                Some(())
            })?;
        }
        Some(encoder.finish())
    }

    /// Commands after which wgpu has the texture as a render target, whatever
    /// the frame did with it last.
    fn settle(&self, device: &wgpu::Device) -> wgpu::CommandBuffer {
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.transition_resources(
            std::iter::empty(),
            std::iter::once(wgpu::TextureTransition {
                texture: &self.texture,
                selector: None,
                state: wgpu::TextureUses::COLOR_TARGET,
            }),
        );
        encoder.finish()
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // SAFETY: the handle this slot made, closed once.
        let _ = unsafe { CloseHandle(self.handle) };
    }
}

/// The last [`Surfaces::set`] given out.
static SETS: AtomicU64 = AtomicU64::new(0);

/// A view's textures, for one size.
pub(crate) struct Surfaces {
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Tells these textures and fence from those of another size or view.
    set: u64,
    slots: Vec<Slot>,
    /// The slot whose frame shows.
    shown: Option<usize>,
    /// Made with the first texture.
    fence: Option<Fence>,
    from_vulkan: Option<FromVulkan>,
}

// SAFETY: the handles are NT handles, valid in the whole process and usable
// from any thread, and Direct3D 12's objects and Direct3D 11's fences and
// devices (never its contexts, which nothing here uses) are free-threaded;
// a view's textures move to the render thread of its GPU views
// (`crate::gpu`) whole, behind a mutex, and are used by one thread at a
// time.
unsafe impl Send for Surfaces {}

/// No shared texture can be made: the device is not Direct3D 12's (nor a GPU
/// view's Vulkan one, [`FromVulkan`]), or it refused one (the view reads its frames back then).
#[derive(Debug)]
pub(crate) struct Unavailable;

impl Surfaces {
    /// Textures of `width` × `height` pixels (none made yet).
    pub(crate) fn new(width: u32, height: u32) -> Surfaces {
        Surfaces {
            width,
            height,
            set: SETS.fetch_add(1, Ordering::Relaxed) + 1,
            slots: Vec::with_capacity(SLOTS),
            shown: None,
            fence: None,
            from_vulkan: None,
        }
    }

    /// Makes them on Vulkan too, with `from`.
    pub(crate) fn with_vulkan(mut self, from: Option<FromVulkan>) -> Surfaces {
        self.from_vulkan = from;
        self
    }

    fn raw(&self, device: &wgpu::Device) -> Option<Raw> {
        if let Some(raw) = raw_device(device) {
            return Some(Raw::D3d12(raw));
        }
        Some(Raw::Vulkan(self.from_vulkan.as_ref()?.device(device)?))
    }

    /// A free texture to render into, one the backend's device is done
    /// with, made on `device` while there are fewer than [`SLOTS`];
    /// `Ok(None)` when all are busy.
    pub(crate) fn free(&mut self, device: &wgpu::Device) -> Result<Option<usize>, Unavailable> {
        let completed = self.fence.as_ref().map_or(0, Fence::completed);
        let free = self.slots.iter().position(|s| {
            s.state.load(Ordering::Acquire) == state::IDLE
                && s.released.load(Ordering::Acquire) <= completed
        });
        if free.is_some() || self.slots.len() == SLOTS {
            return Ok(free);
        }
        let raw = self.raw(device).ok_or(Unavailable)?;
        if self.fence.is_none() {
            self.fence = Some(Fence::new(&raw).ok_or(Unavailable)?);
        }
        self.slots
            .push(slot(device, &raw, self.width, self.height).ok_or(Unavailable)?);
        Ok(Some(self.slots.len() - 1))
    }

    /// The view of slot `i`'s texture.
    pub(crate) fn view(&self, i: usize) -> &wgpu::TextureView {
        &self.slots[i].view
    }

    /// Submits `frame`, number `serial`, which rendered into slot `i`: ready
    /// once the GPU did the work submitted so far (heard at a later device
    /// poll).
    pub(crate) fn submit(
        &mut self,
        i: usize,
        serial: u64,
        queue: &wgpu::Queue,
        frame: wgpu::CommandBuffer,
    ) {
        let slot = &mut self.slots[i];
        if let Some(vulkan) = &slot.vulkan {
            // What is in a texture never drawn into is nothing to take.
            let take = (slot.serial != 0)
                .then(|| slot.hand_over(vulkan, Side::Take))
                .flatten();
            let give = slot.hand_over(vulkan, Side::Give);
            queue.submit(
                take.into_iter()
                    .chain([frame, slot.settle(vulkan)])
                    .chain(give),
            );
        } else {
            queue.submit([frame]);
        }
        slot.serial = serial;
        slot.state.store(state::RENDERING, Ordering::Release);
        let flag = slot.state.clone();
        queue.on_submitted_work_done(move || flag.store(state::DONE, Ordering::Release));
    }

    /// Shows the newest frame done, if newer than the one shown; `true`
    /// when [`Self::shown`] changed. Older frames done go back to the pool
    /// unseen, and so does the one replaced.
    pub(crate) fn collect(&mut self) -> bool {
        let shown_serial = self.shown.map_or(0, |i| self.slots[i].serial);
        let newest = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.state.load(Ordering::Acquire) == state::DONE)
            .max_by_key(|(_, s)| s.serial)
            .map(|(i, _)| i);
        let Some(newest) = newest else {
            return false;
        };
        let chosen_serial = self.slots[newest].serial;
        for (i, s) in self.slots.iter().enumerate() {
            if i != newest
                && s.serial <= chosen_serial
                && s.state.load(Ordering::Acquire) == state::DONE
            {
                s.state.store(state::IDLE, Ordering::Release);
            }
        }
        if chosen_serial <= shown_serial {
            self.slots[newest]
                .state
                .store(state::IDLE, Ordering::Release);
            return false;
        }
        if let Some(old) = self.shown.replace(newest) {
            self.slots[old].state.store(state::IDLE, Ordering::Release);
        }
        self.slots[newest]
            .state
            .store(state::SHOWN, Ordering::Release);
        true
    }

    /// Whether a frame is on its way: rendering, or done and not shown.
    pub(crate) fn pending(&self) -> bool {
        self.slots.iter().any(|s| {
            matches!(
                s.state.load(Ordering::Acquire),
                state::RENDERING | state::DONE
            )
        })
    }

    /// The texture of the frame shown, for the backend to draw in its next
    /// frame: it stays out of the pool until the fence passed the value
    /// returned with it, which the backend signals once that frame is
    /// submitted.
    pub(crate) fn shown(&self) -> Option<SharedTexture> {
        let slot = &self.slots[self.shown?];
        let fence = self.fence.as_ref()?;
        let value = fence.next.fetch_add(1, Ordering::AcqRel);
        slot.released.store(value, Ordering::Release);
        Some(SharedTexture {
            set: self.set,
            texture: slot.handle.0,
            fence: fence.handle.0,
            value,
            width: self.width,
            height: self.height,
        })
    }

    /// The number of the frame shown (0: none yet).
    pub(crate) fn shown_serial(&self) -> u64 {
        self.shown.map_or(0, |i| self.slots[i].serial)
    }

    /// The texture of the frame shown.
    pub(crate) fn shown_texture(&self) -> Option<&wgpu::Texture> {
        self.shown.map(|i| &self.slots[i].texture)
    }

    /// Signals the fence from the CPU, as the backend's device does once a
    /// frame is submitted.
    #[cfg(test)]
    pub(crate) fn signal(&self, value: u64) {
        let Some(fence) = &self.fence else {
            return;
        };
        if let RawFence::D3d12(fence) = &fence.fence {
            // SAFETY: a plain signal on the live fence.
            let _ = unsafe { fence.Signal(value) };
        }
    }
}

/// Holds `queue` at a fence of its own until dropped: work submitted
/// meanwhile finishes only after that, however fast the GPU is.
#[cfg(test)]
pub(crate) struct Stall(ID3D12Fence);

#[cfg(test)]
impl Stall {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Stall> {
        use windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE;
        let raw = raw_device(device)?;
        // SAFETY: a fence of the live device, starting at zero.
        let fence: ID3D12Fence = unsafe { raw.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        // SAFETY: only the raw queue's `Wait` is used, which `Drop` ends.
        let hal = unsafe { queue.as_hal::<wgpu::hal::api::Dx12>() }?;
        // SAFETY: the queue waits on the live fence for value 1.
        unsafe { hal.as_raw().Wait(&fence, 1) }.ok()?;
        Some(Stall(fence))
    }
}

#[cfg(test)]
impl Drop for Stall {
    fn drop(&mut self) {
        // SAFETY: a plain signal on the live fence, which releases the queue.
        let _ = unsafe { self.0.Signal(1) };
    }
}

/// One shared texture of `width` × `height` pixels on `device`, made by
/// `raw`.
fn slot(device: &wgpu::Device, raw: &Raw, width: u32, height: u32) -> Option<Slot> {
    let (handle, texture) = match raw {
        Raw::D3d12(raw) => d3d12_texture(device, raw, width, height)?,
        Raw::Vulkan(d3d) => vulkan_texture(device, d3d, width, height)?,
    };
    Some(Slot {
        handle,
        view: texture.create_view(&Default::default()),
        texture,
        state: Arc::new(AtomicU8::new(state::IDLE)),
        serial: 0,
        released: AtomicU64::new(0),
        vulkan: matches!(raw, Raw::Vulkan(_)).then(|| device.clone()),
    })
}

/// What wgpu is told of a texture `size` pixels large.
fn descriptor(size: wgpu::Extent3d) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("nsh shader surface"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

/// A texture of `d3d`'s and its handle, imported into `device`, a Vulkan one
/// on the same adapter.
fn vulkan_texture(
    device: &wgpu::Device,
    d3d: &ID3D11Device5,
    width: u32,
    height: u32,
) -> Option<(HANDLE, wgpu::Texture)> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
    };
    let mut made: Option<ID3D11Texture2D> = None;
    // SAFETY: a texture of the live device, as described above, written to a
    // local, and a handle to it, which the slot closes on drop.
    let handle = unsafe {
        d3d.CreateTexture2D(&desc, None, Some(&mut made))
            .and_then(|()| {
                let texture = made.ok_or_else(windows::core::Error::empty)?;
                let resource: IDXGIResource1 = texture.cast()?;
                resource.CreateSharedHandle(None, GENERIC_ALL.0, None)
            })
    }
    .inspect_err(|e| log::debug!("shaders: no shared {width}x{height} texture ({e})"))
    .ok()?;
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let descriptor = descriptor(size);
    // SAFETY: the handle is a live texture's of a device on the same adapter,
    // one level and one sample, in `FORMAT`, of the size given; the import
    // keeps the memory.
    let imported = unsafe {
        let hal = device.as_hal::<wgpu::hal::api::Vulkan>()?;
        hal.texture_from_shared_handle(
            handle,
            vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE,
            &wgpu::hal::TextureDescriptor {
                label: descriptor.label,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: descriptor.dimension,
                format: FORMAT,
                usage: wgpu::TextureUses::COLOR_TARGET
                    | wgpu::TextureUses::RESOURCE
                    | wgpu::TextureUses::COPY_SRC,
                memory_flags: wgpu::hal::MemoryFlags::empty(),
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        )
    };
    let imported = match imported {
        Ok(texture) => texture,
        Err(e) => {
            log::debug!("shaders: Vulkan does not take the {width}x{height} texture ({e})");
            // SAFETY: the handle made above, which no slot closes.
            let _ = unsafe { CloseHandle(handle) };
            return None;
        }
    };
    // SAFETY: the descriptor says what `imported` is; first used by a render
    // pass that clears it, as Direct3D 12's below.
    let texture = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Vulkan>(
            imported,
            &descriptor,
            wgpu::TextureUses::UNINITIALIZED,
            true,
        )
    };
    Some((handle, texture))
}

/// A texture of `raw`'s, `device`'s Direct3D 12 device, and its handle.
fn d3d12_texture(
    device: &wgpu::Device,
    raw: &ID3D12Device,
    width: u32,
    height: u32,
) -> Option<(HANDLE, wgpu::Texture)> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: a committed 2D texture of the live device, as described above,
    // in a shared heap, written to a local.
    let made = unsafe {
        raw.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_SHARED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )
    };
    let resource = made
        .inspect_err(|e| log::debug!("shaders: no shared {width}x{height} texture ({e})"))
        .ok()
        .and(resource)?;
    // SAFETY: a handle to the live texture, which the slot closes on drop.
    let handle = unsafe { raw.CreateSharedHandle(&resource, None, GENERIC_ALL.0, None) }
        .inspect_err(|e| log::debug!("shaders: the texture cannot be shared ({e})"))
        .ok()?;
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    // SAFETY: `resource` is a 2D texture of `device`'s Direct3D 12 device,
    // one level and one sample, in `FORMAT`, of the size given.
    let hal_texture = unsafe {
        wgpu::hal::dx12::Device::texture_from_raw(
            resource,
            FORMAT,
            wgpu::TextureDimension::D2,
            size,
            1,
            1,
            // the texture holds the resource itself: nothing else to release with it
            None,
        )
    };
    // SAFETY: the descriptor says what `hal_texture` is. wgpu takes it as
    // initialized (`cleared`) and never clears it: its only first use is a
    // render pass that clears it (`ShaderView::render`).
    let texture = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Dx12>(
            hal_texture,
            &descriptor(size),
            wgpu::TextureUses::UNINITIALIZED,
            true,
        )
    };
    Some((handle, texture))
}

#[cfg(test)]
mod tests {
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_USAGE_STAGING,
        ID3D11Device1, ID3D11DeviceContext, ID3D11DeviceContext4,
    };

    use super::*;

    /// A Vulkan device on the adapter of a window's.
    fn vulkan() -> Option<(wgpu::Device, wgpu::Queue, LUID)> {
        let _one = crate::shader::opening(wgpu::Backends::VULKAN);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let Some(adapter) = vulkan_adapter(&instance) else {
            eprintln!("skipped: no Vulkan adapter shares with the window's");
            return None;
        };
        // SAFETY: only read for what it is.
        let luid = unsafe {
            let hal = adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
            vulkan_luid(
                hal.shared_instance().raw_instance(),
                hal.raw_physical_device(),
            )?
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("a device");
        Some((device, queue, luid))
    }

    /// Red across, green down, and `blue`.
    fn draw(device: &wgpu::Device, target: &wgpu::TextureView, blue: f64) -> wgpu::CommandBuffer {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "override blue: f32;
                 @vertex fn v(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                   return vec4f(f32(i & 1) * 4.0 - 1.0, f32(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
                 }
                 @fragment fn f(@builtin(position) p: vec4f) -> @location(0) vec4f {
                   let at = vec2u(p.xy) % 256;
                   return vec4f(f32(at.x) / 255.0, f32(at.y) / 255.0, blue, 1.0);
                 }"
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("blue", blue)],
                    ..Default::default()
                },
                targets: &[Some(FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        encoder.finish()
    }

    /// The pixels of `shared` as `window`, the backend's device, reads them,
    /// which then signals that it did.
    fn read(window: &ID3D11Device5, shared: &SharedTexture) -> Vec<[u8; 4]> {
        // SAFETY: the view's live texture and fence by their handles, copied
        // into a texture of the device's own, which is mapped while read.
        unsafe {
            let context: ID3D11DeviceContext = window.GetImmediateContext().unwrap();
            let texture: ID3D11Texture2D = window
                .cast::<ID3D11Device1>()
                .unwrap()
                .OpenSharedResource1(HANDLE(shared.texture))
                .unwrap();
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            texture.GetDesc(&mut desc);
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.MiscFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            let mut staging: Option<ID3D11Texture2D> = None;
            window
                .CreateTexture2D(&desc, None, Some(&mut staging))
                .unwrap();
            let staging = staging.unwrap();
            context.CopyResource(&staging, &texture);
            let mut fence: Option<ID3D11Fence> = None;
            window
                .OpenSharedFence(HANDLE(shared.fence), &mut fence)
                .unwrap();
            (context.cast::<ID3D11DeviceContext4>().unwrap())
                .Signal(&fence.unwrap(), shared.value)
                .unwrap();
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .unwrap();
            let pixels = (0..shared.height as usize)
                .flat_map(|y| {
                    let row = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                    std::slice::from_raw_parts(row.cast::<[u8; 4]>(), shared.width as usize)
                })
                .copied()
                .collect();
            context.Unmap(&staging, 0);
            pixels
        }
    }

    /// The window's device reads what Vulkan drew, frame after frame on the
    /// same textures, at sizes a driver may lay out differently.
    #[test]
    fn vulkans_frames_reach_the_windows_device() {
        let Some((device, queue, luid)) = vulkan() else {
            return;
        };
        let window = d3d11_on(luid).expect("a window's device");
        let from = FromVulkan::default();
        let mut serial = 0;
        for (width, height) in [(61, 37), (3840, 2160)] {
            let mut surfaces = Surfaces::new(width, height).with_vulkan(Some(from.clone()));
            let mut seen = std::collections::BTreeSet::new();
            for n in 0..2 * SLOTS as u32 {
                let i = surfaces
                    .free(&device)
                    .expect("shared textures")
                    .expect("the window's device let one go");
                let blue = n as u8 * 40;
                let frame = draw(&device, surfaces.view(i), f64::from(blue) / 255.0);
                serial += 1;
                surfaces.submit(i, serial, &queue, frame);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                assert!(surfaces.collect(), "the frame shows");
                let shared = surfaces.shown().expect("shown");
                seen.insert(shared.texture as usize);
                let pixels = read(&window, &shared);
                let wrong = pixels.iter().enumerate().find(|(at, p)| {
                    let (x, y) = (*at as u32 % width, *at as u32 / width);
                    **p != [blue, (y % 256) as u8, (x % 256) as u8, 255]
                });
                assert_eq!(wrong, None, "frame {n} at {width}x{height}");
            }
            assert!(seen.len() <= SLOTS && seen.len() > 1, "textures come back");
        }
    }

    /// A view that did not ask is told there are none, and reads back.
    #[test]
    fn a_vulkan_device_shares_only_when_asked() {
        let Some((device, ..)) = vulkan() else {
            return;
        };
        assert!(Surfaces::new(8, 8).free(&device).is_err());
    }
}
