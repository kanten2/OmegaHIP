$ErrorActionPreference = 'Stop'
$target = if ($env:WEBUI_GGUF) { Get-Item -LiteralPath $env:WEBUI_GGUF }
Write-Host '終了は Web UI の生成設定 → OmegaHIP 終了、Ctrl+C、または omega-hip.exe stop --port 19488 を使用してください。'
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
    throw '本体 GGUF を指定してください。分割モデルは第1ファイルを選びます。'
}
if ($model.Name -match '-00001-of-00002\.gguf$' -and
    !(Test-Path -LiteralPath ($model.FullName -replace '-00001-of-', '-00002-of-'))) {
    throw '分割モデルの第2ファイルを同じフォルダーに置いてください。'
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
Write-Host '起動後にブラウザーが開きます。サーバーの終了はこの画面で Ctrl+C を押してください。'
& "$PSScriptRoot\omega-hip.exe" @params
exit $LASTEXITCODE
