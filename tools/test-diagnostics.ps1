# PowerShell 7, Chrome + Playwright. Use -WithoutDraft only with a separate draft-free model directory.
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Runtime,
    [switch]$WithoutDraft,
    [int]$WaitSeconds=180
)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/gpu-availability.ps1"
$mutex=[Threading.Mutex]::new($false,'Local\Inkling-RX7900XTX')
$held=$false
$mode=if($WithoutDraft){'off'}else{'on'}
$out=Join-Path (Resolve-Path target) "diagnostics-$mode-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $out | Out-Null
Write-Host $out
$checks=0
function Confirm-GpuIdle([int]$runner=0) {
    $state=Get-InklingGpuState -Runner $runner
    $script:checks++
    if($state.Busy.Count){throw "Excluded: $($state.Busy)"}
}
try {
    try{$held=$mutex.WaitOne([timespan]::FromSeconds($WaitSeconds))}
    catch [Threading.AbandonedMutexException]{$held=$true}
    if(!$held){throw 'GPU mutex busy'}
    $end=[datetime]::UtcNow.AddSeconds($WaitSeconds)
    while(($state=Get-InklingGpuState).Busy.Count){
        Write-Host "Waiting for $($state.Busy)"
        if([datetime]::UtcNow -gt $end){throw 'GPU busy'}
        Start-Sleep -Seconds 4
    }
    $info=[Diagnostics.ProcessStartInfo]::new('node')
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    $info.RedirectStandardInput=$true
    $info.RedirectStandardOutput=$true
    foreach($key in @($info.Environment.Keys)){
        if($key -match '^(INKLING_|QWEN)'){$info.Environment.Remove($key) | Out-Null}
    }
    foreach($arg in @("$PSScriptRoot/test_diagnostics.cjs",$Engine,$Models,$Runtime,$out,$mode)){
        $info.ArgumentList.Add([string]$arg)
    }
    1..3 | ForEach-Object { Confirm-GpuIdle }
    $worker=[Diagnostics.Process]::Start($info)
    while(!$worker.HasExited){
        Confirm-GpuIdle $worker.Id
        $next=$worker.StandardOutput.ReadLineAsync()
        $end=[datetime]::UtcNow.AddMinutes(6)
        while(!$next.IsCompleted){
            if([datetime]::UtcNow -ge $end){throw 'Timed out'}
            Confirm-GpuIdle $worker.Id
            Start-Sleep -Milliseconds 200
        }
        if(!$next.Result){break}
        Write-Host $next.Result
        Confirm-GpuIdle $worker.Id
        $worker.StandardInput.WriteLine('go')
    }
    if(!$worker.WaitForExit(10000) -or $worker.ExitCode -ne 0 -or !(Test-Path "$out/passed.json")){throw 'Verification failed'}
    Confirm-GpuIdle $worker.Id
    @{engine=(Get-FileHash $Engine).Hash;checks=$checks;mode=$mode} | ConvertTo-Json | Set-Content "$out/verified.json"
    Write-Host "Verified $checks checks"
} finally {
    if($worker -and !$worker.HasExited){$worker.Kill($true);$worker.WaitForExit()}
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
