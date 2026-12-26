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

fn query_device_info(hip: &Library, index: i32) -> Result<Candidate> {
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
        // Query by visible ordinal without creating a context on a skipped adapter.
        // hipDeviceAttributeIntegrated = 16 in hip_runtime_api.h.
        let mut flag = 0;
        let integrated = (attribute(&mut flag, 16, index) == 0).then_some(flag != 0);
        let total = hip.get::<unsafe extern "C" fn(*mut usize,i32)->i32>(b"hipDeviceTotalMem")?;
        let mut vram_total_bytes = 0;
        hip_status("hipDeviceTotalMem",total(&mut vram_total_bytes,index))?;
        Ok(Candidate { integrated, info: DeviceInfo {
            device_index: index,
            name,
            major,
            minor,
            wave_size,
            has_dp4a: wave_size == 32 && Target::parse(&gcn_arch_name).is_ok(),
            has_wmma: wave_size == 32 && Target::parse(&gcn_arch_name).is_ok_and(Target::wmma),
            gcn_arch_name,
            supports_graph,
            vram_free_bytes: 0,
            vram_total_bytes,
        }})
    }
}

/// HIP already applies HIP_VISIBLE_DEVICES. Never map these indices back to physical ordinals.
pub(crate) struct Candidate {
    pub info: DeviceInfo,
    pub integrated: Option<bool>,
}

pub(crate) struct Scan {
    pub devices: Vec<Candidate>,
    pub unreadable: Vec<i32>,
    pub selected: std::result::Result<usize, String>,
}

pub(crate) const DEVICE_HINT: &str =
    "Check HIP_VISIBLE_DEVICES (visible GPUs) and ROCM_DEVICE (zero-based visible index).";

fn choose(devices: &[Candidate], requested: Option<&str>) -> std::result::Result<usize, String> {
    if let Some(raw) = requested.filter(|s| !s.is_empty()) {
        let index = raw.parse::<i32>().ok().filter(|n| *n >= 0)
            .ok_or("ROCM_DEVICE must be a non-negative integer")?;
        let pos = devices.iter().position(|d| d.info.device_index == index)
            .ok_or_else(|| format!("ROCM_DEVICE={index} unavailable"))?;
        return devices[pos].info.target().map(|_| pos)
            .map_err(|_| format!("ROCM_DEVICE={index} unsupported ISA or wave size"));
    }
    devices.iter().enumerate().filter(|(_, d)| d.info.target().is_ok())
        .max_by_key(|(_, d)| (d.integrated != Some(true), d.info.vram_total_bytes,
                               std::cmp::Reverse(d.info.device_index)))
        .map(|(i, _)| i).ok_or_else(|| "No supported Wave32 GPU".to_owned())
}

impl Scan {
    pub fn status(&self, pos: usize) -> &'static str {
        if self.selected.as_ref().ok() == Some(&pos) { "selected" }
        else if self.devices[pos].info.target().is_err() { "unsupported" }
        else { "skipped" }
    }

    fn summary(&self) -> String {
        let mut lines = vec![];
        for (pos, d) in self.devices.iter().enumerate() {
            let i = &d.info;
            lines.push(format!("#{} {} {} {} MiB {}{}", i.device_index, i.name, i.gcn_arch_name,
                i.vram_total_bytes >> 20, self.status(pos), if d.integrated == Some(true) {" iGPU"} else {""}));
        }
        for i in &self.unreadable { lines.push(format!("#{i} query failed")); }
        if lines.is_empty() { lines.push("none".into()); }
        lines.join(", ")
    }

    fn position(&self) -> Result<usize> {
        Ok(*self.selected.as_ref().map_err(|e| format!(
            "{e}. Detected: {}. Supported: {}. {DEVICE_HINT}", self.summary(), TARGETS.join(", ")))?)
    }

    pub fn activate(&self, hip: &Library) -> Result<DeviceInfo> {
        let pos = self.position()?;
        let mut info = self.devices[pos].info.clone();
        unsafe {
            let set = hip.get::<unsafe extern "C" fn(i32)->i32>(b"hipSetDevice")?;
            hip_status("hipSetDevice", set(info.device_index))?;
            let mem = hip.get::<MemInfo>(b"hipMemGetInfo")?;
            hip_status("hipMemGetInfo", mem(&mut info.vram_free_bytes, &mut info.vram_total_bytes))?;
        }
        Ok(info)
    }
}

pub(crate) fn scan_devices(hip: &Library) -> Result<Scan> {
    let mut count = 0;
    unsafe {
        let get = hip.get::<unsafe extern "C" fn(*mut i32)->i32>(b"hipGetDeviceCount")?;
        let status = get(&mut count);
        // hipErrorNoDevice is also returned for an empty visibility mask.
        if status == 100 { count = 0; } else { hip_status("hipGetDeviceCount", status)?; }
    }
    let mut devices = Vec::new();
    let mut unreadable = Vec::new();
    for index in 0..count {
        match query_device_info(hip, index) {
            Ok(d) => devices.push(d),
            Err(_) => unreadable.push(index),
        }
    }
    let requested = std::env::var_os("ROCM_DEVICE").map(|s| s.to_string_lossy().into_owned());
    let selected = choose(&devices, requested.as_deref());
    Ok(Scan { devices, unreadable, selected })
}

pub(crate) fn select_rdna_device(hip: &Library) -> Result<DeviceInfo> {
    let scan = scan_devices(hip)?;
    let info = scan.activate(hip)?;
    eprintln!("HIP devices: {}", scan.summary());
    Ok(info)
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    fn card(index:i32, arch:&str, mib:usize, integrated:bool) -> Candidate {
        Candidate { integrated:Some(integrated), info: DeviceInfo {
            name: if integrated {"AMD Radeon Graphics"} else {"RX 7800 XT"}.into(),
            device_index:index, gcn_arch_name:arch.into(), major:11, minor:0, wave_size:32,
            has_dp4a:true, has_wmma:true, supports_graph:true, vram_free_bytes:0,
            vram_total_bytes:mib<<20,
        }}
    }
    #[test]
    fn mixed_visible_indices_and_preference() {
        let d=[card(0,"gfx1036",512,true),card(1,"gfx1101",16384,false)];
        assert_eq!(choose(&d,None),Ok(1));
        assert!(choose(&d,Some("0")).unwrap_err().contains("ROCM_DEVICE=0"));
        assert!(choose(&d,Some("2")).is_err());
        assert!(choose(&d,Some("private-host")).unwrap_err().find("private-host").is_none());
        assert!(choose(&[],None).is_err());
    }
    #[test]
    fn unsupported_inventory_and_explicit_error() {
        let devices=vec![card(0,"gfx1036",512,true)];
        for request in [None,Some("0")] {
            let scan=Scan{selected:choose(&devices,request),devices:vec![card(0,"gfx1036",512,true)],unreadable:vec![]};
            let message=scan.position().unwrap_err().to_string();
            for label in ["#0","AMD Radeon Graphics","gfx1036","512 MiB","HIP_VISIBLE_DEVICES","ROCM_DEVICE"].into_iter().chain(TARGETS) {
                assert!(message.contains(label));
            }
        }
    }
    #[test]
    fn discrete_then_memory_then_lowest_visible_index() {
        let d=[card(0,"gfx1101",32768,true),card(1,"gfx1102",8192,false),
               card(2,"gfx1201",16384,false),card(3,"gfx1100",16384,false)];
        assert_eq!(choose(&d,None),Ok(2));
        assert_eq!(choose(&d,Some("1")),Ok(1));
        assert_eq!(choose(&d,Some("0")),Ok(0));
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

#[test]
fn wmma_source_intrinsics_preserve_f32_or_i32_accumulation() {
    const ALLOWED_BUILTINS: &[&str] = &[
        "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32",
        "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32",
        "__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32",
    ];
    let kernels_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut checked_files = 0usize;
    let mut found_builtins = 0usize;
    for entry in std::fs::read_dir(&kernels_dir).expect("read kernels/") {
        let path = entry.unwrap().path();
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext != "hip" && ext != "h" {
            continue;
        }
        checked_files += 1;
        let text = std::fs::read_to_string(&path).expect("read kernel source");
        let mut cur_fn = String::from("<file>");
        let mut has_f16 = false;
        let mut has_bf16 = false;
        for (lineno, line) in text.lines().enumerate() {
            if line.contains("__global__") {
                assert!(
                    !(has_f16 && has_bf16),
                    "mixed FP16/BF16 WMMA in {} ({})",
                    cur_fn,
                    path.display()
                );
                cur_fn = line.trim().to_string();
                has_f16 = false;
                has_bf16 = false;
            }
            let mut rest = line;
            while let Some(pos) = rest.find("__builtin_amdgcn_wmma_") {
                let tail = &rest[pos..];
                let end = tail
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .unwrap_or(tail.len());
                let name = &tail[..end];
                assert!(
                    ALLOWED_BUILTINS.contains(&name),
                    "disallowed WMMA builtin {name} at {}:{}; only F32/I32-accumulating Wave32 builtins are permitted",
                    path.display(),
                    lineno + 1
                );
                if name.ends_with("_f16_w32") {
                    has_f16 = true;
                } else if name.ends_with("_bf16_w32") {
                    has_bf16 = true;
                }
                found_builtins += 1;
                rest = &tail[end..];
            }
        }
        assert!(
            !(has_f16 && has_bf16),
            "mixed FP16/BF16 WMMA in {} ({})",
            cur_fn,
            path.display()
        );
    }
    assert!(checked_files >= 10, "expected kernel sources in kernels/");
    assert!(found_builtins >= 10, "expected RDNA3 WMMA intrinsics in kernels/");
}

#[test]
fn hip_targets_manifest_enforces_isa_wmma_and_zero_spills() {
    const ALLOWED_OPS: &[&str] = &[
        "v_wmma_f32_16x16x16_f16",
        "v_wmma_f32_16x16x16_bf16",
        "v_wmma_i32_16x16x16_iu8",
    ];
    const NON_WMMA_DEFAULT_MODULES: &[&str] = &[
        "muse-glimmer",
        "qwen35",
    ];
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("hip-targets.json");
    let raw = std::fs::read_to_string(&manifest_path).expect("read hip-targets.json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse hip-targets.json");
    let modules = parsed.as_object().expect("hip-targets.json root object");
    assert!(!modules.is_empty(), "hip-targets.json must not be empty");
    for (mod_name, isa_map) in modules {
        let isas = isa_map.as_object().expect("module ISA map");
        for &arch in &TARGETS {
            let rec = isas
                .get(arch)
                .unwrap_or_else(|| panic!("missing {arch} in {mod_name}"))
                .as_object()
                .expect("ISA record object");
            let spills = rec["vgpr_spills"].as_u64().unwrap_or(1);
            assert_eq!(spills, 0, "VGPR spills in {mod_name}-{arch}: {spills}");
            let wmma = rec["wmma"].as_u64().unwrap_or(0);
            if arch.starts_with("gfx12") {
                assert_eq!(wmma, 0, "RDNA4 WMMA forbidden in {mod_name}-{arch}");
            }
            if NON_WMMA_DEFAULT_MODULES.contains(&mod_name.as_str()) {
                assert_eq!(wmma, 0, "default non-WMMA module {mod_name}-{arch} must have 0 WMMA");
            }
            if let Some(ops) = rec.get("wmma_ops").and_then(|v| v.as_object()) {
                for op in ops.keys() {
                    assert!(
                        ALLOWED_OPS.contains(&op.as_str()),
                        "disallowed WMMA opcode {op} in {mod_name}-{arch}"
                    );
                }
            }
        }
    }
}
