param([Parameter(Mandatory)][string]$Models,[Parameter(Mandatory)][string]$Runtime,
      [Parameter(Mandatory)][string]$TempParent,
      [ValidateSet('serve','router','bat','folder','file')][string[]]$Modes=@('serve','router','bat','folder','file'))
# Run from the repository root in a dedicated pwsh. TempParent and Models share a volume.
$ErrorActionPreference='Stop'
. "$PSScriptRoot/gpu-availability.ps1"
Get-ChildItem Env: | Where-Object Name -Match '^(INKLING_|QWEN)' | ForEach-Object {
    [Environment]::SetEnvironmentVariable($_.Name,$null,'Process')
}
$version = (Select-String -Path Cargo.toml -Pattern '^version\s*=\s*"([0-9.]+)"$').Matches[0].Groups[1].Value
$archive=(Resolve-Path "dist/omega-hip-v$version-windows-x64.zip").Path
if((Get-FileHash $archive).Hash -ne (Get-Content "$archive.sha256").Split(' ')[0]){throw 'Checksum mismatch'}
$parent=(Resolve-Path -LiteralPath $TempParent).Path
$folder='OmegaHIP setup '+[guid]::NewGuid().ToString('N')
$root=(New-Item -ItemType Directory -Path (Join-Path $parent $folder)).FullName
$mutex=[Threading.Mutex]::new($false,'Local\Inkling-RX7900XTX')
$held=$false
$checks=0
function Confirm-Free([int]$runner=0){
    do {
        $state=Get-InklingGpuState -Runner $runner
        $script:checks++
        if(!$state.Busy.Count){return}
        if($runner){throw "Contention: $($state.Busy)"}
        Write-Host "Waiting for $($state.Busy)"
        Start-Sleep -Seconds 3
    }while($true)
}
function Test-Listening([int]$port){
    return [bool]([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object Port -eq $port)
}
function Invoke-CheckedPost($path,$json){
    Confirm-Free $server.Id
    $post=Start-Job -ScriptBlock {
        param($url,$body)
        Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120
    } -ArgumentList "$base$path",$json
    try {
        do{Confirm-Free $server.Id}while($post.State -in 'NotStarted','Running')
        Receive-Job $post -ErrorAction Stop
    }finally{Remove-Job $post -Force}
}
try {
    Expand-Archive -LiteralPath $archive -DestinationPath $root -Force
    $base='http://127.0.0.1:19488'
    $dense='Qwen3.8-27B-UD-Q4_K_M'
    $ids=@('Inkling-2-Mini-UD-Q4_K_M','Qwen3.6-35B-A3B-UD-Q4_K_XL',$dense,'Qwen4-35B-A3B-UD-IQ3_XXS')
    $files=$ids[0..2]+@('Qwen3.8-27B-DFlash2-Q4_K_M','Inkling-2-Mini-DFlash2-Draft-Q8_0',
        ($ids[3]+'-00001-of-00002'),($ids[3]+'-00002-of-00002'))
    foreach($name in $files){
        New-Item -ItemType HardLink -Path "$root/models/$name.gguf" -Target "$Models/$name.gguf" | Out-Null
    }
    Push-Location -LiteralPath $root
    try {
        $help=.\omega-hip.exe --help
        if($LASTEXITCODE -or $help[0] -notlike "OmegaHIP v$version*"){throw 'Help failed'}
        .\omega-hip.exe inspect-dflash .\models\Qwen3.8-27B-UD-Q4_K_M.gguf .\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf
        if($LASTEXITCODE){throw 'Qwen draft failed'}
        .\omega-hip.exe inspect-dflash .\models\Inkling-2-Mini-UD-Q4_K_M.gguf .\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf
        if($LASTEXITCODE){throw 'Inkling draft failed'}
        foreach($name in 'amdhip64_7','amd_comgr','rocm_kpack','ggml','ggml-base','ggml-cpu-haswell','libomp','llama','nvfp4_hip'){
            Copy-Item -LiteralPath "$Runtime/$name.dll" -Destination "$root/runtime/bin/"
        }
        try{$held=$mutex.WaitOne()}catch [Threading.AbandonedMutexException]{$held=$true}
        foreach($mode in $Modes){
            foreach($attempt in 1..5){
                if($attempt -gt 1){Start-Sleep -Seconds (5*$attempt)}
                $server=$null
                $direct=$mode -in 'serve','file'
                $bat=$mode -in 'bat','folder','file'
                $log=if($bat){"$root/console.log"}else{"$root/server.err"}
                try{
                    if(Test-Listening 19488){throw 'Port 19488 in use'}
                    $arguments=if($direct){@('serve',".\models\$dense.gguf",'--draft','.\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf')}
                        else{@('router','--models-dir','.\models','--listen','127.0.0.1:19488')}
                    if($bat){
                        foreach($item in 'stop','stopped','console.log'){
                            $marker=Join-Path $root $item
                            if(Test-Path -LiteralPath $marker){Remove-Item -LiteralPath $marker}
                        }
                        $launch=@('-X','utf8',('"'+$PSScriptRoot+'/release_console.py"'),('"'+$root+'"'))
                        if($mode -eq 'folder'){$launch+=('"'+$root+'\models"')}
                        if($mode -eq 'file'){$launch+=('"'+$root+'\models\'+$dense+'.gguf"')}
                        Confirm-Free
                        $server=Start-Process python -ArgumentList $launch -WindowStyle Hidden -PassThru -RedirectStandardError "$root/helper.err"
                    }else{
                        Confirm-Free
                        $server=Start-Process "$root/omega-hip.exe" -WorkingDirectory $root -ArgumentList $arguments -WindowStyle Hidden -PassThru -RedirectStandardError $log
                    }
                    $until=(Get-Date).AddSeconds(100)
                    do{
                        Confirm-Free $server.Id
                        $lines=if(Test-Path $log){Get-Content $log -Raw}
                        if($server.HasExited -or (Get-Date) -gt $until){throw "Startup failed $lines"}
                    }until($lines -match 'Web UI: http://127\.0\.0\.1:19488/')
                    Confirm-Free $server.Id
                    $listed=@((Invoke-RestMethod "$base/v1/models").data.id)
                    if($direct){
                        if(($listed -join ',') -ne $dense -or (Invoke-RestMethod "$base/health").status -ne 'ok'){throw 'Direct health or ID mismatch'}
                    }else{
                        if(($listed -join ',') -ne ($ids -join ',')){throw "Unexpected IDs $listed"}
                        if((Invoke-WebRequest "$base/health" -SkipHttpErrorCheck).StatusCode -ne 404){throw 'Router health changed'}
                        if($lines -notmatch 'Draft: .*Qwen3.8-27B-DFlash2' -or $lines -notmatch 'Draft: .*Inkling-2-Mini-DFlash2'){throw 'Missing pair'}
                        $body = @{model='Qwen3.8-27B-UD-Q4_K_M'} | ConvertTo-Json
                        $ready=Invoke-CheckedPost '/api/models/load' $body
                        if($ready.status -ne 'ready' -or $ready.model -ne $dense){throw 'Load failed'}
                    }
                    $body=@{model=$dense;messages=@(@{role='user';content='Reply with only the number: 2 + 2'});temperature=0;max_tokens=32;chat_template_kwargs=@{enable_thinking=$false}} | ConvertTo-Json -Depth 6
                    $result=Invoke-CheckedPost '/v1/chat/completions' $body
                    $answer=$result.choices[0].message.content
                    if($answer -notlike '*4*'){throw "Unexpected answer $answer"}
                    Confirm-Free $server.Id
                    Write-Host "$mode attempt=$attempt ids=$listed answer=$answer"
                    break
                }catch{
                    if($_.Exception.Message -notlike 'Contention:*' -or $attempt -eq 5){throw}
                    Write-Host "Excluded $mode $attempt $($_.Exception.Message)"
                }finally{
                    if($server -and !$server.HasExited){
                        if($bat){
                            New-Item -ItemType File -Path "$root/stop" | Out-Null
                            if(!$server.WaitForExit(25000) -or !(Test-Path "$root/stopped")){throw "Ctrl+C failed $(Get-Content "$root/helper.err")"}
                        }else{$server.Kill();$server.WaitForExit()}
                    }
                    if($server){
                        for($i=0;$i -lt 20 -and (Test-Listening 19488);$i++){Start-Sleep -Milliseconds 250}
                        if(Test-Listening 19488){throw 'Test port still occupied'}
                        # Allow the router job to release mapped DLLs and inherited log handles.
                        if(!$direct){Start-Sleep -Seconds 2}
                    }
                }
            }
        }
        Write-Host "GPU checks=$checks"
    }finally{Pop-Location}
}finally{
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
    if((Resolve-Path -LiteralPath $root).Path -ne (Join-Path $parent $folder)){throw 'Unexpected temporary directory'}
    for($retry=0;$retry -lt 12;$retry++){
        try{Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction Stop;break}
        catch{if($retry -eq 11){throw};Start-Sleep -Milliseconds 500}
    }
    if(Test-Path -LiteralPath $root){throw 'Cleanup failed'}
}
