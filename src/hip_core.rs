//! Model-agnostic Windows ROCm/HIP device discovery and runtime DLL resolution.
use libloading::os::windows::Library;
use std::{
    error::Error,
    ffi::{CStr, c_char, c_void},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;

const HIP_DLL_FLAGS: u32 = 0x100 | 0x1000;
const HIP_DLL_NAMES: &[&str] = &["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"];


pub(crate) const TARGETS: [&str; 5] = ["gfx1100","gfx1101","gfx1102","gfx1200","gfx1201"];

#[derive(Clone, Copy, Debug, serde::Serialize, PartialEq, Eq)]
pub(crate) struct Target(usize);

impl Target {
    pub(crate) fn parse(raw: &str) -> Result<Self> {
        let arch = raw.split(':').next().unwrap_or_default().trim();
        TARGETS.iter().position(|a| a.eq_ignore_ascii_case(arch)).map(Self)
            .ok_or_else(|| format!("Unsupported HIP gcnArchName={raw:?}. Supported: {}",TARGETS.join(", ")).into())
    }

    pub(crate) fn wmma(self) -> bool { TARGETS[self.0].starts_with("gfx11") }

    pub(crate) fn image(self, images: Images) -> &'static [u8] { images[self.0] }
}

pub(crate) type Images = [&'static [u8];5];

macro_rules! hip_images {
    ($name:literal) => {{
        macro_rules! image {
            ($isa:literal) => {
                include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"),"/kernels/",$name,"-",$isa,".co")) as &'static [u8]
            };
        }
        [image!("gfx1100"),image!("gfx1101"),image!("gfx1102"),image!("gfx1200"),image!("gfx1201")]
    }};
}
pub(crate) use hip_images;

// Windows x64 hipDeviceProp_tR0600, verified with offsetof and sizeof in hip_runtime_api.h.
// Resolve only the versioned entry point. Never use this layout with an unversioned ABI.
#[repr(C,align(8))]
struct PropertiesR0600 {
    prefix: [u8;1160],
    arch: [u8;256],
    suffix: [u8;56],
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct DeviceInfo {
    pub gcn_arch_name: String,
    pub device_index: i32,
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub wave_size: i32,
    pub has_dp4a: bool,
    pub has_wmma: bool,
    pub supports_graph: bool,
    pub vram_free_bytes: usize,
    pub vram_total_bytes: usize,
}

impl DeviceInfo {
    pub(crate) fn target(&self) -> Result<Target> {
        let target=Target::parse(&self.gcn_arch_name)?;
        if self.wave_size!=32 {
            return Err(format!("{} requires Wave32, got {}", self.gcn_arch_name, self.wave_size).into());
        }
        Ok(target)
    }
}

fn hip_status(call: &str, code: i32) -> Result<()> {
    if code != 0 {
        return Err(format!("{call} returned HIP error {code}").into());
    }
    Ok(())
}

/// Resolve the directory containing HIP/tokenizer runtime DLLs.
/// Search order when `explicit` is None:
/// 1. `<exe_dir>/runtime/bin`
/// 2. `<exe_dir>`
/// 3. `PATH` entries containing `amdhip64*.dll`
pub(crate) fn resolve_runtime_bin(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        let canon = dir.canonicalize().map_err(|e| format!("runtime-bin {}: {e}", dir.display()))?;
        if find_hip_dll(&canon).is_some() {
            return Ok(canon);
        }
        return Err(format!("amdhip64 DLL not found in {}", canon.display()).into());
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("runtime").join("bin"));
            candidates.push(dir.to_path_buf());
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        candidates.extend(std::env::split_paths(&path_var));
    }
    for dir in candidates {
        if dir.is_dir() && find_hip_dll(&dir).is_some() {
            if let Ok(canon) = dir.canonicalize() {
                return Ok(canon);
            }
        }
    }
    Err("HIP runtime DLL (amdhip64_7.dll) not found; pass --runtime-bin <dir>".into())
}

pub(crate) fn find_hip_dll(dir: &Path) -> Option<PathBuf> {
    HIP_DLL_NAMES
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
}

pub(crate) fn load_hip_library(runtime_bin: &Path) -> Result<Library> {
    let dll = find_hip_dll(runtime_bin)
        .ok_or_else(|| format!("amdhip64 DLL not found in {}", runtime_bin.display()))?;
    unsafe { Ok(Library::load_with_flags(dll, HIP_DLL_FLAGS)?) }
}

pub(crate) fn load_optional_nvfp4_library(runtime_bin: &Path) -> Result<Option<Library>> {
    let path = runtime_bin.join("nvfp4_hip.dll");
    if !path.is_file() {
        return Ok(None);
    }
    unsafe {
        let kernel = Library::load_with_flags(path, HIP_DLL_FLAGS)?;
        let version = kernel.get::<unsafe extern "C" fn() -> u32>(b"nvfp4_abi_version")?();
        if version != 1 {
            return Err(format!("Unsupported nvfp4_hip ABI {version}").into());
        }
        Ok(Some(kernel))
    }
}

fn query_device_info(hip: &Library, index: i32) -> Result<DeviceInfo> {
    unsafe {
        let props=hip.get::<unsafe extern "C" fn(*mut PropertiesR0600,i32)->i32>(b"hipGetDevicePropertiesR0600")?;
        let mut properties:PropertiesR0600=std::mem::zeroed();
        hip_status("hipGetDevicePropertiesR0600",props(&mut properties,index))?;
        let gcn_arch_name=String::from_utf8_lossy(properties.arch.split(|&x|x==0).next().unwrap_or_default()).into_owned();
        let get_name = hip.get::<unsafe extern "C" fn(*mut c_char, i32, i32) -> i32>(b"hipDeviceGetName")?;
        let attribute = hip.get::<unsafe extern "C" fn(*mut i32, i32, i32) -> i32>(b"hipDeviceGetAttribute")?;
        let arch = hip.get::<unsafe extern "C" fn(*mut i32, *mut i32, i32) -> i32>(b"hipDeviceComputeCapability")?;
        let mut text = [0 as c_char; 256];
        hip_status("hipDeviceGetName", get_name(text.as_mut_ptr(), text.len() as i32, index))?;
        let name = CStr::from_ptr(text.as_ptr()).to_string_lossy().into_owned();
        let mut wave_size = 0;
        // hipDeviceAttributeWarpSize = 87 in HIP runtime ABI.
        hip_status("hipDeviceGetAttribute(warpSize)", attribute(&mut wave_size, 87, index))?;
        let (mut major, mut minor) = (0, 0);
        hip_status("hipDeviceComputeCapability", arch(&mut major, &mut minor, index))?;
        let graph_symbols: &[&[u8]] = &[
            b"hipStreamBeginCapture",
            b"hipStreamEndCapture",
            b"hipGraphInstantiate",
            b"hipGraphLaunch",
            b"hipGraphExecDestroy",
            b"hipGraphDestroy",
        ];
        let supports_graph = graph_symbols.iter().all(|s| hip.get::<*const c_void>(s).is_ok());
        let (mut vram_free_bytes, mut vram_total_bytes) = (0usize, 0usize);
        let info=hip.get::<MemInfo>(b"hipMemGetInfo")?;
        hip_status("hipMemGetInfo",info(&mut vram_free_bytes, &mut vram_total_bytes))?;
        Ok(DeviceInfo {
            device_index: index,
            name,
            major,
            minor,
            wave_size,
            has_dp4a: wave_size == 32 && Target::parse(&gcn_arch_name).is_ok(),
            has_wmma: wave_size == 32 && Target::parse(&gcn_arch_name).is_ok_and(Target::wmma),
            gcn_arch_name,
            supports_graph,
            vram_free_bytes,
            vram_total_bytes,
        })
    }
}

/// Select the target RDNA3/4 GPU device, set it active via `hipSetDevice`, and return its capabilities.
/// Respects `ROCM_DEVICE` (numeric index) when specified; otherwise prefers the first RDNA3/4 GPU
/// (breaking ties toward the highest-VRAM / RX 7900 XTX device).
pub(crate) fn select_rdna_device(hip: &Library) -> Result<DeviceInfo> {
    unsafe {
        let count_fn = hip.get::<unsafe extern "C" fn(*mut i32) -> i32>(b"hipGetDeviceCount")?;
        let set_device = hip.get::<unsafe extern "C" fn(i32) -> i32>(b"hipSetDevice")?;
        let mut count = 0;
        hip_status("hipGetDeviceCount", count_fn(&mut count))?;
        if count <= 0 {
            return Err("no HIP GPU devices found".into());
        }
        if let Some(raw) = std::env::var("ROCM_DEVICE").ok().filter(|s| !s.is_empty()) {
            let index: i32 = raw.parse().map_err(|_| "ROCM_DEVICE must be a non-negative integer")?;
            if !(0..count).contains(&index) {
                return Err(format!("ROCM_DEVICE={index} out of range (0..{count})").into());
            }
            hip_status("hipSetDevice", set_device(index))?;
            let info=query_device_info(hip,index)?;
            info.target()?;
            return Ok(info);
        }
        let mut unsupported=Vec::new();
        let mut best: Option<DeviceInfo> = None;
        for index in 0..count {
            hip_status("hipSetDevice", set_device(index))?;
            let info = query_device_info(hip, index)?;
            if let Err(e)=info.target() {
                unsupported.push(e.to_string());
                continue;
            }
            let replace = match &best {
                None => true,
                Some(cur) => {
                    info.vram_total_bytes > cur.vram_total_bytes
                        || (info.vram_total_bytes == cur.vram_total_bytes
                            && info.name.contains("RX 7900 XTX")
                            && !cur.name.contains("RX 7900 XTX"))
                }
            };
            if replace {
                best = Some(info);
            }
        }
        let chosen = best.ok_or_else(||unsupported.join("; "))?;
        hip_status("hipSetDevice", set_device(chosen.device_index))?;
        Ok(chosen)
    }
}

/// Probe GPU capabilities and free VRAM, returning the loaded HIP library handle
/// so the caller can keep `amdhip64*.dll` resident until `Runtime::load` opens it
/// (avoiding a redundant DLL unload + cold HIP re-initialization during startup).
pub(crate) fn probe_device(runtime_bin: &Path) -> Result<(DeviceInfo, Library)> {
    let hip = load_hip_library(runtime_bin)?;
    let info = select_rdna_device(&hip)?;
    Ok((info, hip))
}

#[test]
fn dispatch_matches_embedded_elf_and_suffixes() {
    assert_eq!(std::mem::size_of::<PropertiesR0600>(),1472);
    assert_eq!(std::mem::offset_of!(PropertiesR0600,arch),1160);
    let images=hip_images!("control");
    for (i,arch) in TARGETS.iter().enumerate() {
        let t=Target::parse(&format!("{arch}:sramecc-:xnack-")).unwrap();
        assert_eq!(t,Target::parse(arch).unwrap());
        assert_eq!(t.wmma(),i<3);
        let image=t.image(images);
        assert_eq!(&image[..4],b"\x7fELF");
        let tag=format!("amdgcn-amd-amdhsa--{arch}");
        assert!(image.windows(tag.len()).any(|w| w==tag.as_bytes()));
    }
    for raw in ["gfx1103:xnack+","gfx12010","gfx900",""] {
        let msg=Target::parse(raw).unwrap_err().to_string();
        assert!(msg.contains(raw) && TARGETS.iter().all(|name|msg.contains(name)));
    }
}
