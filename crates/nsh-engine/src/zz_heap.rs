//! PROBE, not for merging: who allocates what stays (HumanHarness/MOGA#2936).
//!
//! With `ZZ_HEAP_DIR` set, every Rust allocation made after the first GPU view keeps its stack. A file `go` in that
//! folder ends an epoch and writes `<n>.rust.txt` (live allocations born two epochs ago or earlier, by stack) and, on
//! Windows, `<n>.heap.tsv` (the blocks of every heap Rust did not make, by size and by what their first word points at).
#![allow(clippy::all, unsafe_code, missing_docs, warnings)]
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::HashMap,
    fmt::Write as _,
    sync::{
        Mutex, Once,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

const DEPTH: usize = 48;
type Stack = [usize; DEPTH];

pub struct Tracking;
#[global_allocator]
static GLOBAL: Tracking = Tracking;

static ON: AtomicBool = AtomicBool::new(false);
static EPOCH: AtomicU32 = AtomicU32::new(0);
thread_local!(static INSIDE: Cell<bool> = const { Cell::new(false) });

#[derive(Clone, Copy)]
struct Born {
    size: usize,
    stack: u32,
    epoch: u32,
}
#[derive(Default)]
struct Table {
    live: HashMap<usize, Born>,
    ids: HashMap<Stack, u32>,
    stacks: Vec<Stack>,
}
static TABLE: Mutex<Option<Table>> = Mutex::new(None);

/// Runs `f` unless this thread is in here already.
fn once_inside(f: impl FnOnce()) {
    let _ = INSIDE.try_with(|i| {
        if !i.replace(true) {
            f();
            i.set(false);
        }
    });
}

fn add(at: usize, size: usize) {
    if at == 0 || !ON.load(Ordering::Relaxed) {
        return;
    }
    once_inside(|| {
        let mut stack = [0; DEPTH];
        let (mut n, mut skip) = (0, 0);
        // SAFETY: only this thread's own frames are walked, into a buffer of its own.
        unsafe {
            backtrace::trace_unsynchronized(|f| {
                skip += 1;
                if skip > 3 {
                    stack[n] = f.ip() as usize;
                    n += 1;
                }
                n < DEPTH
            });
        }
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = table.as_mut() else { return };
        let stack = match t.ids.get(&stack) {
            Some(&id) => id,
            None => {
                let id = t.stacks.len() as u32;
                t.stacks.push(stack);
                t.ids.insert(stack, id);
                id
            }
        };
        let epoch = EPOCH.load(Ordering::Relaxed);
        t.live.insert(at, Born { size, stack, epoch });
    });
}

fn gone(at: usize) {
    if ON.load(Ordering::Relaxed) {
        once_inside(|| {
            if let Some(t) = TABLE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                t.live.remove(&at);
            }
        });
    }
}

// SAFETY: every call goes to the system's allocator unchanged.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        add(p as usize, l.size());
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        add(p as usize, l.size());
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // before it is free: another thread may get the same address at once
        gone(p as usize);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        gone(p as usize);
        let to = unsafe { System.realloc(p, l, size) };
        if to.is_null() {
            add(p as usize, l.size());
        } else {
            add(to as usize, size);
        }
        to
    }
}

/// Starts recording, once, when `ZZ_HEAP_DIR` is set.
pub fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let Some(dir) = std::env::var_os("ZZ_HEAP_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        *TABLE.lock().unwrap() = Some(Table::default());
        ON.store(true, Ordering::SeqCst);
        std::thread::spawn(move || {
            // what this thread allocates is not recorded
            INSIDE.with(|i| i.set(true));
            loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                if !dir.join("go").exists() {
                    continue;
                }
                let n = EPOCH.fetch_add(1, Ordering::SeqCst) + 1;
                let (live, stacks) = {
                    let t = TABLE.lock().unwrap();
                    let t = t.as_ref().unwrap();
                    (t.live.clone(), t.stacks.clone())
                };
                let _ = std::fs::write(dir.join(format!("{n}.rust.txt")), rust(n, &live, &stacks));
                #[cfg(windows)]
                let _ = std::fs::write(dir.join(format!("{n}.heap.tsv")), foreign::blocks(&live));
                let _ = std::fs::remove_file(dir.join("go"));
            }
        });
    });
}

fn rust(n: u32, live: &HashMap<usize, Born>, stacks: &[Stack]) -> String {
    let mut out = String::new();
    let total: usize = live.values().map(|b| b.size).sum();
    let _ = writeln!(out, "epoch {n}: {} live, {total} bytes", live.len());
    let mut by_epoch: std::collections::BTreeMap<u32, (usize, usize)> = Default::default();
    // by stack: bytes, blocks, and blocks per epoch born in
    let mut by: HashMap<u32, (usize, usize, std::collections::BTreeMap<u32, usize>)> =
        HashMap::new();
    for b in live.values() {
        let e = by_epoch.entry(b.epoch).or_default();
        e.0 += b.size;
        e.1 += 1;
        if b.epoch + 2 <= n {
            let s = by.entry(b.stack).or_default();
            s.0 += b.size;
            s.1 += 1;
            *s.2.entry(b.epoch).or_default() += 1;
        }
    }
    for (e, (bytes, blocks)) in by_epoch {
        let _ = writeln!(out, "born in epoch {e}: {bytes} bytes in {blocks} blocks");
    }
    let mut by: Vec<_> = by.into_iter().collect();
    // those of several epochs first: what stays each time
    by.sort_by_key(|(_, (bytes, _, e))| std::cmp::Reverse((e.len().min(4), *bytes)));
    for (id, (bytes, blocks, epochs)) in by.into_iter().take(60) {
        let _ = writeln!(out, "\n{bytes} bytes in {blocks} blocks, by epoch {epochs:?}");
        for &ip in stacks[id as usize].iter().filter(|&&ip| ip != 0) {
            let mut named = false;
            backtrace::resolve(ip as *mut _, |s| {
                named = true;
                let name = s.name().map(|n| n.to_string()).unwrap_or_default();
                let file = s.filename().map(|f| f.display().to_string()).unwrap_or_default();
                let _ = writeln!(out, "    {name}  {file}:{}", s.lineno().unwrap_or(0));
            });
            if !named {
                let _ = writeln!(out, "    {ip:#x}");
            }
        }
    }
    out
}

#[cfg(windows)]
mod foreign {
    use super::*;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Entry {
        data: *mut c_void,
        size: u32,
        overhead: u8,
        region: u8,
        flags: u16,
        more: [usize; 3],
    }
    const BUSY: u16 = 4;
    const FROM_ADDRESS: u32 = 4;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcessHeaps(n: u32, heaps: *mut *mut c_void) -> u32;
        fn HeapLock(heap: *mut c_void) -> i32;
        fn HeapUnlock(heap: *mut c_void) -> i32;
        fn HeapWalk(heap: *mut c_void, e: *mut Entry) -> i32;
        fn GetModuleHandleExW(flags: u32, at: *const c_void, m: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(m: *mut c_void, name: *mut u16, n: u32) -> u32;
    }

    fn module(at: usize) -> Option<String> {
        let mut m = std::ptr::null_mut();
        let mut name = [0u16; 512];
        // SAFETY: the address is only looked up; the module's count is left as it is (flag 2).
        let n = unsafe {
            if GetModuleHandleExW(FROM_ADDRESS | 2, at as *const _, &mut m) == 0 {
                return None;
            }
            GetModuleFileNameW(m, name.as_mut_ptr(), 512)
        } as usize;
        let name = String::from_utf16_lossy(&name[..n]);
        let name = name.rsplit('\\').next().unwrap_or("").to_owned();
        Some(format!("{name}+{:#x}", at - m as usize))
    }

    pub fn blocks(live: &HashMap<usize, Born>) -> String {
        let mut heaps = [std::ptr::null_mut(); 256];
        // SAFETY: the buffer holds 256 handles.
        let n = unsafe { GetProcessHeaps(256, heaps.as_mut_ptr()) } as usize;
        let mut out = String::from("heap\tsize\tfirst word points at\tblocks\tbytes\n");
        // made before a heap is locked, and large enough not to grow
        let mut found: Vec<(usize, u32, usize)> = Vec::with_capacity(6_000_000);
        for (h, &heap) in heaps[..n.min(256)].iter().enumerate() {
            found.clear();
            // SAFETY: the heap is locked while it is walked, so its blocks stay; only the first word of a block of 8
            // bytes or more is read.
            unsafe {
                if HeapLock(heap) == 0 {
                    continue;
                }
                let mut e: Entry = std::mem::zeroed();
                while HeapWalk(heap, &mut e) != 0 && found.len() < found.capacity() {
                    if e.flags & BUSY != 0 {
                        let at = e.data as usize;
                        let first = if e.size >= 8 { *(at as *const usize) } else { 0 };
                        found.push((at, e.size, first));
                    }
                }
                HeapUnlock(heap);
            }
            let mut by: HashMap<(u32, usize), (usize, usize)> = HashMap::new();
            let (mut rust, mut other) = (0usize, 0usize);
            for &(at, size, first) in &found {
                // an over-aligned Rust block starts a little into its heap block
                if live.contains_key(&at) || (1..=8).any(|k| live.contains_key(&(at + 16 * k))) {
                    rust += size as usize;
                    continue;
                }
                other += size as usize;
                let e = by.entry((size, first)).or_default();
                e.0 += 1;
                e.1 += size as usize;
            }
            // words that point into no module are one group for each size
            let mut named: HashMap<(u32, String), (usize, usize)> = HashMap::new();
            let mut modules: HashMap<usize, String> = HashMap::new();
            for ((size, first), (blocks, bytes)) in by {
                let what = modules
                    .entry(first)
                    .or_insert_with(|| module(first).unwrap_or_else(|| "-".into()))
                    .clone();
                let e = named.entry((size, what)).or_default();
                e.0 += blocks;
                e.1 += bytes;
            }
            let _ = writeln!(out, "# heap {h}: Rust's recorded {rust}, others {other}");
            let mut named: Vec<_> = named.into_iter().collect();
            named.sort_by_key(|(_, (_, bytes))| std::cmp::Reverse(*bytes));
            for ((size, what), (blocks, bytes)) in named {
                let _ = writeln!(out, "{h}\t{size}\t{what}\t{blocks}\t{bytes}");
            }
        }
        out
    }
}

#[test]
fn it_names_what_stays() {
    let dir = std::env::temp_dir().join("zz-heap-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: a test on its own (run with --test-threads=1 and this filter).
    unsafe { std::env::set_var("ZZ_HEAP_DIR", &dir) };
    start();
    for n in 1..=4 {
        std::mem::forget(vec![1u8; 77_777]);
        std::fs::write(dir.join("go"), "").unwrap();
        while dir.join("go").exists() {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        eprintln!("{n}");
    }
    let last = std::fs::read_to_string(dir.join("4.rust.txt")).unwrap();
    eprintln!("{}", &last[..last.len().min(2500)]);
    assert!(last.contains("it_names_what_stays") && last.contains("233331 bytes in 3 blocks"));
}
