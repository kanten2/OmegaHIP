//! Match Windows display adapters by AMD PCI vendor and HIP name.
//! Registry paths, adapter IDs and raw strings never leave this module.
use windows_sys::Win32::{Graphics::Gdi::*, System::Registry::*};

fn text(buf: &[u16]) -> String {
    String::from_utf16_lossy(buf.split(|&c| c==0).next().unwrap_or_default())
}

fn version(raw: &str) -> Option<[u16; 4]> {
    let mut parts=raw.split('.');
    let mut result=[0;4];
    for part in &mut result {
        let s=parts.next()?;
        if !s.bytes().all(|c| c.is_ascii_digit()) {return None}
        *part=s.parse().ok()?;
    }
    (parts.next().is_none() && result[0]!=0).then_some(result)
}

// AMD RN-RAD-WIN-24-5-1 lists Windows Driver Store 31.0.24033.1003.
// A historical reference for advice only, NOT a minimum driver for Core 10.
// Later branches, OEM builds and other cards have no verified cutoff.
pub(super) fn legacy(raw: &str) -> bool {
    version(raw).is_some_and(|v| v <= [31,0,24033,1003])
}

fn registry(path: &str, field: *const u16) -> Option<String> {
    let path: Vec<u16> = path.encode_utf16().chain([0]).collect();
    let mut buf = [0u16; 256];
    let mut bytes = std::mem::size_of_val(&buf) as u32;
    // SAFETY: both names are NUL-terminated, REG_SZ only, size in bytes.
    let rc = unsafe {
        RegGetValueW(HKEY_LOCAL_MACHINE, path.as_ptr(), field, RRF_RT_REG_SZ,
            std::ptr::null_mut(), buf.as_mut_ptr().cast(), &mut bytes)
    };
    (rc == 0).then(|| text(&buf))
}

fn read_version(device: &DISPLAY_DEVICEW) -> Option<[u16;4]> {
    let key = text(&device.DeviceKey);
    let prefix = r"\Registry\Machine\";
    if !key.get(..prefix.len())?.eq_ignore_ascii_case(prefix) { return None }
    version(&registry(&key[prefix.len()..], windows_sys::core::w!("DriverVersion"))?)
}

// Some drivers omit DriverVersion from the volatile display key. Look up
// matching Display class records. Stale, conflicting versions stay unknown.
fn class_version(name: &str) -> String {
    use windows_sys::core::w;
    const CLASS: &str = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
    let mut values = std::collections::BTreeSet::new();
    if !name.starts_with("AMD ") { return unique(&values) }
    let path: Vec<_> = CLASS.encode_utf16().chain([0]).collect();
    let mut key = std::ptr::null_mut();
    // SAFETY: open read-only, bound subkey names, close the handle after enumeration.
    unsafe {
        if RegOpenKeyExW(HKEY_LOCAL_MACHINE, path.as_ptr(), 0, KEY_ENUMERATE_SUB_KEYS, &mut key) != 0 {
            return unique(&values);
        }
        for index in 0.. {
            let mut buf = [0u16; 256];
            let mut len = buf.len() as u32;
            let rc = RegEnumKeyExW(key, index, buf.as_mut_ptr(), &mut len,
                std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            if rc != 0 {
                if rc != windows_sys::Win32::Foundation::ERROR_NO_MORE_ITEMS { values.clear(); }
                break;
            }
            let sub = text(&buf);
            if sub.len() != 4 || !sub.bytes().all(|c| c.is_ascii_digit()) { continue }
            let path = format!(r"{CLASS}\{sub}");
            if registry(&path, w!("DriverDesc")).is_some_and(|s| name.eq_ignore_ascii_case(s.trim()))
                && registry(&path, w!("ProviderName")).is_some_and(|s| s.starts_with("Advanced Micro Devices") || s == "AMD")
            {
                if let Some(v) = registry(&path, w!("DriverVersion")).and_then(|s| version(&s)) {
                    values.insert(v);
                }
            }
        }
        RegCloseKey(key);
    }
    unique(&values)
}

fn unique(values: &std::collections::BTreeSet<[u16;4]>) -> String {
    if values.len()==1 {
        let [a,b,c,d]=*values.first().unwrap();
        format!("{a}.{b}.{c}.{d}")
    } else {"unknown".into()}
}

pub(super) fn display(name: Option<&str>) -> String {
    let mut values=std::collections::BTreeSet::new();
    for index in 0.. {
        let mut d=DISPLAY_DEVICEW{cb:std::mem::size_of::<DISPLAY_DEVICEW>() as u32,..Default::default()};
        // SAFETY: null enumerates adapters, d is a sized writable record.
        if unsafe{EnumDisplayDevicesW(std::ptr::null(),index,&mut d,0)}==0 {break}
        if !text(&d.DeviceID).to_ascii_uppercase().starts_with(r"PCI\VEN_1002&") {continue}
        if name.is_some_and(|n| !n.eq_ignore_ascii_case(text(&d.DeviceString).trim())) {continue}
        if let Some(v)=read_version(&d){values.insert(v);}
    }
    if values.is_empty() {
        if let Some(n) = name { return class_version(n); }
    }
    unique(&values)
}

#[test]
fn driver_advisory_is_not_a_compatibility_test() {
    assert!(legacy("31.0.24033.1003"));
    assert!(legacy("30.0.1.1"));
    assert!(!legacy("32.0.32031.5009"));
    for s in ["unknown","24.5.1","31.2.3.4.host","0.0.0.0",concat!("C", r":\private")] {
        assert_eq!(version(s),None);
        assert!(!legacy(s));
    }
    assert_eq!(unique(&Default::default()),"unknown");
    assert_eq!(unique(&[[31,0,1,1],[32,0,1,1]].into()),"unknown");
}
