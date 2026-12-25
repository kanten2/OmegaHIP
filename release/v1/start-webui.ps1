$ErrorActionPreference = 'Stop'
$rawLang = if ($env:OMEGA_LANG) { $env:OMEGA_LANG } else { [Globalization.CultureInfo]::CurrentUICulture.Name }
$lowLang = ($rawLang -replace '_', '-').ToLowerInvariant()
$uiLang = if ($lowLang -like 'ja*') { 'ja' }
    elseif ($lowLang -like 'zh-hant*' -or $lowLang -like 'zh-tw*' -or $lowLang -like 'zh-hk*' -or $lowLang -like 'zh-mo*') { 'zh-Hant' }
    elseif ($lowLang -like 'zh*') { 'zh-Hans' }
    elseif ($lowLang -like 'ko*') { 'ko' }
    elseif ($lowLang -like 'es*') { 'es' }
    elseif ($lowLang -like 'pt*') { 'pt-BR' }
    elseif ($lowLang -like 'de*') { 'de' }
    elseif ($lowLang -like 'fr*') { 'fr' }
    else { 'en' }
$msgTable = @{
    'en'      = @{ stop = 'To exit, use Settings -> Exit OmegaHIP in the Web UI, Ctrl+C, or omega-hip.exe stop --port 19488.'; base = 'Specify a base GGUF file. For split models, choose the first shard.'; shard2 = 'Place the second shard of the split model in the same folder.'; open = 'The browser will open after startup. Press Ctrl+C in this window to stop the server.' }
    'ja'      = @{ stop = '終了は Web UI の生成設定 → OmegaHIP 終了、Ctrl+C、または omega-hip.exe stop --port 19488 を使用してください。'; base = '本体 GGUF を指定してください。分割モデルは第1ファイルを選びます。'; shard2 = '分割モデルの第2ファイルを同じフォルダーに置いてください。'; open = '起動後にブラウザーが開きます。サーバーの終了はこの画面で Ctrl+C を押してください。' }
    'zh-Hans' = @{ stop = '要退出，请在 Web UI 生成设置中点击“退出 OmegaHIP”，或按 Ctrl+C，或运行 omega-hip.exe stop --port 19488。'; base = '请指定本体 GGUF 文件。分片模型请选择第 1 个文件。'; shard2 = '请将分片模型的第 2 个文件放在同一目录中。'; open = '启动后将自动打开浏览器。按 Ctrl+C 可停止服务器。' }
    'zh-Hant' = @{ stop = '若要結束，請在 Web UI 生成設定中點選「結束 OmegaHIP」，或按 Ctrl+C，或執行 omega-hip.exe stop --port 19488。'; base = '請指定本體 GGUF 檔案。分片模型請選擇第 1 個檔案。'; shard2 = '請將分片模型的第 2 個檔案放在同一資料夾中。'; open = '啟動後會開啟瀏覽器。按 Ctrl+C 可停止伺服器。' }
    'ko'      = @{ stop = '종료하려면 Web UI 생성 설정 -> OmegaHIP 종료, Ctrl+C 또는 omega-hip.exe stop --port 19488을 사용하세요.'; base = '본체 GGUF 파일을 지정하세요. 분할 모델은 첫 번째 파일을 선택합니다.'; shard2 = '분할 모델의 두 번째 파일을 같은 폴더에 두세요.'; open = '시작 후 브라우저가 열립니다. 서버를 종료하려면 이 창에서 Ctrl+C를 누르세요.' }
    'es'      = @{ stop = 'Para salir, usa Ajustes -> Salir de OmegaHIP en la Web UI, Ctrl+C o omega-hip.exe stop --port 19488.'; base = 'Especifica un archivo GGUF base. Para modelos divididos, elige el primer fragmento.'; shard2 = 'Coloca el segundo fragmento del modelo dividido en la misma carpeta.'; open = 'El navegador se abrirá al iniciar. Pulsa Ctrl+C en esta ventana para detener el servidor.' }
    'pt-BR'   = @{ stop = 'Para sair, use Configurações -> Sair do OmegaHIP na Web UI, Ctrl+C ou omega-hip.exe stop --port 19488.'; base = 'Especifique um arquivo GGUF base. Para modelos divididos, escolha o primeiro fragmento.'; shard2 = 'Coloque o segundo fragmento do modelo dividido na mesma pasta.'; open = 'O navegador abrirá após iniciar. Pressione Ctrl+C nesta janela para parar o servidor.' }
    'de'      = @{ stop = 'Zum Beenden: Einstellungen -> OmegaHIP beenden in der Web UI, Ctrl+C oder omega-hip.exe stop --port 19488.'; base = 'Bitte eine Basis-GGUF-Datei angeben. Bei geteilten Modellen die erste Datei wählen.'; shard2 = 'Bitte die zweite Datei des geteilten Modells im selben Ordner ablegen.'; open = 'Der Browser öffnet sich nach dem Start. Zum Stoppen in diesem Fenster Ctrl+C drücken.' }
    'fr'      = @{ stop = 'Pour quitter, utilisez Paramètres -> Quitter OmegaHIP dans la Web UI, Ctrl+C ou omega-hip.exe stop --port 19488.'; base = 'Spécifiez un fichier GGUF de base. Pour un modèle découpé, choisissez le premier fragment.'; shard2 = 'Placez le deuxième fragment du modèle découpé dans le même dossier.'; open = 'Le navigateur s''ouvrira après le démarrage. Appuyez sur Ctrl+C dans cette fenêtre pour arrêter le serveur.' }
}
$m = $msgTable[$uiLang]
$target = if ($env:WEBUI_GGUF) { Get-Item -LiteralPath $env:WEBUI_GGUF }
Write-Host $m.stop
if (!$target -or $target.PSIsContainer) {
    $folder = if ($target) { $target.FullName } else { Join-Path $PSScriptRoot 'models' }
    & "$PSScriptRoot\omega-hip.exe" router --models-dir $folder --listen '127.0.0.1:19488' --open
    exit $LASTEXITCODE
}
function Test-FirstShard($name) {
    return $name -notmatch '-(?!00001-)\d{5}-of-\d+\.gguf$'
}
$draftPattern = 'dflash|draft'
$model = $target
if ($model.Extension -ne '.gguf' -or $model.Name -match $draftPattern -or !(Test-FirstShard $model.Name)) {
    throw $m.base
}
if ($model.Name -match '-00001-of-00002\.gguf$' -and
    !(Test-Path -LiteralPath ($model.FullName -replace '-00001-of-', '-00002-of-'))) {
    throw $m.shard2
}
$params = @('serve', $model.FullName, '--open', '--runtime-bin', "$PSScriptRoot\runtime\bin")
if ($model.Name -match '^(Inkling[-_. ]?2[-_. ]?Mini|Qwen3\.8[-_. ]27B)\b') {
    $prefix = [regex]::Escape($Matches[1])
    $drafts = @(Get-ChildItem -LiteralPath $model.DirectoryName -File -Filter '*.gguf' |
        Where-Object { $_.Name -match "^$prefix\b.*dflash[-_. ]?2\b" -and (Test-FirstShard $_.Name) } | Sort-Object Name)
    if ($drafts.Count) {
        $draft = $drafts[0]
        Write-Host "Draft: $($draft.Name)"
        $params += @('--draft', $draft.FullName)
    } elseif ($model.Name -match '^Inkling') {
        $env:INKLING_SPEC_DFLASH2 = '0'
    }
}
Write-Host "Model: $($model.Name)"
Write-Host $m.open
& "$PSScriptRoot\omega-hip.exe" @params
exit $LASTEXITCODE
