//! Lightweight 10-locale message helper for user-facing CLI & router notices.
//! Machine-readable JSON outputs and flags remain English-only.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Locale {
    En,
    Ja,
    ZhHans,
    ZhHant,
    Ko,
    Es,
    PtBr,
    De,
    Fr,
    EnAu,
}

pub fn parse_locale(raw: &str) -> Locale {
    let low = raw.trim().to_ascii_lowercase().replace('_', "-");
    let tag = low.split('.').next().unwrap_or("");
    if tag == "en-au" || tag.starts_with("en-au-") { return Locale::EnAu; }
    if tag.starts_with("ja") { return Locale::Ja; }
    if tag.starts_with("zh-hant") || tag.starts_with("zh-tw") || tag.starts_with("zh-hk") || tag.starts_with("zh-mo") {
        return Locale::ZhHant;
    }
    if tag.starts_with("zh") { return Locale::ZhHans; }
    if tag.starts_with("ko") { return Locale::Ko; }
    if tag.starts_with("es") { return Locale::Es; }
    if tag.starts_with("pt") { return Locale::PtBr; }
    if tag.starts_with("de") { return Locale::De; }
    if tag.starts_with("fr") { return Locale::Fr; }
    Locale::En
}

#[cfg(windows)]
fn os_locale_name() -> Option<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultLocaleName(lp_locale_name: *mut u16, cch_locale_name: i32) -> i32;
    }
    let mut buf = [0u16; 85];
    // SAFETY: valid fixed-size UTF-16 buffer passed to Win32 GetUserDefaultLocaleName.
    let len = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
    if len > 1 {
        Some(String::from_utf16_lossy(&buf[..(len as usize - 1)]))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn os_locale_name() -> Option<String> {
    None
}

pub fn current() -> Locale {
    for key in ["OMEGA_LANG", "LC_ALL", "LANG"] {
        if let Ok(val) = std::env::var(key) && !val.trim().is_empty() {
            return parse_locale(&val);
        }
    }
    os_locale_name().map_or(Locale::En, |s| parse_locale(&s))
}

pub fn port_in_use(addr: std::net::SocketAddr, err: &std::io::Error) -> String {
    let p = addr.port();
    match current() {
        Locale::Ja => format!("http://{addr}/ ポート使用中。OmegaHIP の既存インスタンス稼働中なら Ctrl+C または omega-hip.exe stop --port {p} で終了してください ({err})"),
        Locale::ZhHans => format!("http://{addr}/ 端口已被占用。若已有 OmegaHIP 实例正在运行，请按 Ctrl+C 或执行 omega-hip.exe stop --port {p} 停止 ({err})"),
        Locale::ZhHant => format!("http://{addr}/ 連接埠已被佔用。若已有 OmegaHIP 實例正在執行，請按 Ctrl+C 或執行 omega-hip.exe stop --port {p} 停止 ({err})"),
        Locale::Ko => format!("http://{addr}/ 포트가 사용 중입니다. 기존 OmegaHIP 인스턴스가 실행 중이면 Ctrl+C 또는 omega-hip.exe stop --port {p} 로 종료하세요 ({err})"),
        Locale::Es => format!("http://{addr}/ puerto en uso. Si ya hay una instancia de OmegaHIP activa, deténla con Ctrl+C o omega-hip.exe stop --port {p} ({err})"),
        Locale::PtBr => format!("http://{addr}/ porta em uso. Se já houver uma instância do OmegaHIP em execução, pare com Ctrl+C ou omega-hip.exe stop --port {p} ({err})"),
        Locale::De => format!("http://{addr}/ Port bereits belegt. Falls OmegaHIP bereits läuft, mit Ctrl+C oder omega-hip.exe stop --port {p} beenden ({err})"),
        Locale::Fr => format!("http://{addr}/ port déjà utilisé. Si une instance d'OmegaHIP est active, arrêtez-la avec Ctrl+C ou omega-hip.exe stop --port {p} ({err})"),
        Locale::EnAu => format!("http://{addr}/ port is already in use. If OmegaHIP is already running, stop it with Ctrl+C or omega-hip.exe stop --port {p} ({err})"),
        Locale::En => format!("http://{addr}/ port already in use. If OmegaHIP is already running, stop it with Ctrl+C or omega-hip.exe stop --port {p} ({err})"),
    }
}

pub fn standalone_unload_err() -> &'static str {
    match current() {
        Locale::Ja => "単体 serve・外部モデルは解放できません。単体 serve は OmegaHIP 終了を使用してください。",
        Locale::ZhHans => "无法卸载独立 serve 或外部模型。独立 serve 请使用“退出 OmegaHIP”。",
        Locale::ZhHant => "無法卸載獨立 serve 或外部模型。獨立 serve 請使用「結束 OmegaHIP」。",
        Locale::Ko => "단독 serve 또는 외부 모델은 해제할 수 없습니다. 단독 serve는 OmegaHIP 종료를 사용하세요.",
        Locale::Es => "No se pueden descargar modelos de serve independiente o externos. Usa Salir de OmegaHIP.",
        Locale::PtBr => "Não é possível descarregar modelos de serve isolado ou externos. Use Sair do OmegaHIP.",
        Locale::De => "Einzel-Serve oder externe Modelle können nicht entladen werden. Nutze OmegaHIP beenden.",
        Locale::Fr => "Impossible de décharger un serveur autonome ou un modèle externe. Utilisez Quitter OmegaHIP.",
        Locale::En | Locale::EnAu => "Cannot unload standalone serve or external models. Use Exit OmegaHIP for standalone serve.",
    }
}

pub fn press_ctrl_c() -> &'static str {
    match current() {
        Locale::Ja => "終了するには Ctrl+C を押してください。",
        Locale::ZhHans => "按 Ctrl+C 退出。",
        Locale::ZhHant => "按 Ctrl+C 結束。",
        Locale::Ko => "종료하려면 Ctrl+C를 누르세요.",
        Locale::Es => "Pulsa Ctrl+C para salir.",
        Locale::PtBr => "Pressione Ctrl+C para sair.",
        Locale::De => "Zum Beenden Ctrl+C drücken.",
        Locale::Fr => "Appuyez sur Ctrl+C pour quitter.",
        Locale::En | Locale::EnAu => "Press Ctrl+C to exit.",
    }
}

pub fn missing_shard(shard: &std::path::Path) -> String {
    match current() {
        Locale::Ja => format!("分割 GGUF が不足しているためスキップ: {}", shard.display()),
        Locale::ZhHans => format!("缺少分片 GGUF，已跳过: {}", shard.display()),
        Locale::ZhHant => format!("缺少分片 GGUF，已略過: {}", shard.display()),
        Locale::Ko => format!("분할 GGUF가 누락되어 건너뜀: {}", shard.display()),
        Locale::Es => format!("Omitiendo por fragmento GGUF faltante: {}", shard.display()),
        Locale::PtBr => format!("Ignorando por fragmento GGUF ausente: {}", shard.display()),
        Locale::De => format!("Übersprungen wegen fehlendem GGUF-Teil: {}", shard.display()),
        Locale::Fr => format!("Ignoré en raison d'un fragment GGUF manquant : {}", shard.display()),
        Locale::En | Locale::EnAu => format!("Skipping due to missing GGUF shard: {}", shard.display()),
    }
}

pub fn place_base_gguf(dir: &std::path::Path, err: &std::io::Error) -> String {
    match current() {
        Locale::Ja => format!("{} に本体 GGUF を配置してください: {err}", dir.display()),
        Locale::ZhHans => format!("请将本体 GGUF 放入 {}: {err}", dir.display()),
        Locale::ZhHant => format!("請將本體 GGUF 放入 {}: {err}", dir.display()),
        Locale::Ko => format!("{} 에 본체 GGUF를 배치하세요: {err}", dir.display()),
        Locale::Es => format!("Coloca los archivos GGUF base en {}: {err}", dir.display()),
        Locale::PtBr => format!("Coloque os arquivos GGUF base em {}: {err}", dir.display()),
        Locale::De => format!("Basis-GGUF-Dateien in {} ablegen: {err}", dir.display()),
        Locale::Fr => format!("Placez les fichiers GGUF de base dans {} : {err}", dir.display()),
        Locale::En | Locale::EnAu => format!("Place base GGUF files in {}: {err}", dir.display()),
    }
}

pub fn multiple_drafts(id: &str) -> String {
    match current() {
        Locale::Ja => format!("{id}: 複数の対応ドラフトから名前順で選択"),
        Locale::ZhHans => format!("{id}: 检测到多个匹配草稿模型，按名称顺序选择"),
        Locale::ZhHant => format!("{id}: 偵測到多個相符草稿模型，依名稱順序選擇"),
        Locale::Ko => format!("{id}: 일치하는 여러 드래프트 중 이름순으로 선택"),
        Locale::Es => format!("{id}: múltiples borradores compatibles, eligiendo el primero por nombre"),
        Locale::PtBr => format!("{id}: múltiplos rascunhos compatíveis, escolhendo o primeiro por nome"),
        Locale::De => format!("{id}: mehrere passende Drafts gefunden, wähle ersten nach Name"),
        Locale::Fr => format!("{id} : plusieurs brouillons compatibles, sélection par ordre alphabétique"),
        Locale::En | Locale::EnAu => format!("{id}: multiple matching drafts found, selecting first by name"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_locale_handles_all_10_locales() {
        assert_eq!(parse_locale("en"), Locale::En);
        assert_eq!(parse_locale("en-US"), Locale::En);
        assert_eq!(parse_locale("en-AU"), Locale::EnAu);
        assert_eq!(parse_locale("en_AU.UTF-8"), Locale::EnAu);
        assert_eq!(parse_locale("ja-JP"), Locale::Ja);
        assert_eq!(parse_locale("zh-CN"), Locale::ZhHans);
        assert_eq!(parse_locale("zh-Hans"), Locale::ZhHans);
        assert_eq!(parse_locale("zh-TW"), Locale::ZhHant);
        assert_eq!(parse_locale("zh-HK"), Locale::ZhHant);
        assert_eq!(parse_locale("zh-Hant"), Locale::ZhHant);
        assert_eq!(parse_locale("ko-KR"), Locale::Ko);
        assert_eq!(parse_locale("es-ES"), Locale::Es);
        assert_eq!(parse_locale("pt-BR"), Locale::PtBr);
        assert_eq!(parse_locale("de-DE"), Locale::De);
        assert_eq!(parse_locale("fr-FR"), Locale::Fr);
        assert_eq!(parse_locale("it-IT"), Locale::En);
    }
}
