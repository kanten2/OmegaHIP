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
    $seen=@{}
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
        if($env:OMEGA_TEST_PORTABLE -eq '1'){
            if($next.Result -in 'UI-generation','UI-unload'){
                $all=Get-CimInstance Win32_Process -Filter "Name='omega-hip.exe'"
                $routerId=($all | Where-Object ParentProcessId -eq $worker.Id).ProcessId
                $childId=($all | Where-Object ParentProcessId -eq $routerId).ProcessId
                $modules=@((Get-Process -Id $childId).Modules | Where-Object { [IO.Path]::GetDirectoryName($_.FileName) -eq $Runtime } | Select-Object -ExpandProperty ModuleName)
                foreach($dll in 'amdhip64_7.dll','amd_comgr.dll','rocm_kpack.dll'){
                    if($dll -notin $modules){throw "Missing runtime module $dll"}
                }
                $seen[[string]$childId]=$modules
                $seen | ConvertTo-Json | Set-Content "$out/modules.json"
            }
            if($next.Result -eq 'shutdown'){
                if(!$seen.Count){throw 'No child observed'}
                foreach($childId in $seen.Keys){
                    if(Get-Process -Id $childId -ErrorAction SilentlyContinue){throw 'Child still running'}
                    $rows=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory
                    if(!$rows){throw 'GPU counters unavailable'}
                    $bytes=($rows | Where-Object Name -Match "pid_$($childId)_" | Measure-Object DedicatedUsage -Sum).Sum
                    if($bytes){throw 'Dedicated VRAM still allocated'}
                    Write-Host "Released child $childId, dedicated VRAM 0 B"
                }
            }
        }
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
