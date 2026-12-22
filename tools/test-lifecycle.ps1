# PowerShell 7, Chrome and Playwright. No changes to other servers.
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Models,
    [Parameter(Mandatory)][string]$Runtime,
    [int]$WaitSeconds=120,
    [switch]$ExitOnly
)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/gpu-availability.ps1"
$mutex=[Threading.Mutex]::new($false,'Local\Inkling-RX7900XTX')
$held=$false
$log=Join-Path (Resolve-Path target) "lifecycle-$([guid]::NewGuid()).log"
function Confirm-Available {
    $state=Get-InklingGpuState -Runner $server.Id
    if ($state.Busy.Count) {throw "Excluded due to contention: $($state.Busy)"}
    $state
}
function Wait-UI($expected){
    $line=$ui.StandardOutput.ReadLineAsync()
    $end=[datetime]::UtcNow.AddSeconds(270)
    while(!$line.IsCompleted){
        if([datetime]::UtcNow -gt $end){throw "Timed out: $expected"}
        $null=Confirm-Available
        Start-Sleep -Milliseconds 300
    }
    if ($line.Result -ne $expected){throw "UI failed at $expected"}
}
function Get-DedicatedBytes([int[]]$Ids) {
    $rows=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop)
    if(!$rows.Count){throw 'Missing GPU counters'}
    [long](($rows | Where-Object {$_.Name -match 'pid_(\d+)_' -and [int]$Matches[1] -in $Ids} |
        Measure-Object -Property DedicatedUsage -Sum).Sum)
}
function Get-AdapterBytes {
    $rows=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction Stop)
    if(!$rows.Count){throw 'Missing adapter counters'}
    [long]($rows | Measure-Object -Property DedicatedUsage -Sum).Sum
}
function Test-LoadedExit($mode) {
    $info=[Diagnostics.ProcessStartInfo]::new('python')
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    $info.RedirectStandardInput=$true
    $info.RedirectStandardOutput=$true
    foreach($arg in @("$PSScriptRoot/test_model_exit.py",$Engine,$Models,$Runtime,$mode)){
        $info.ArgumentList.Add([string]$arg)
    }
    $helper=[Diagnostics.Process]::Start($info)
    try {
        $id=[int]$helper.StandardOutput.ReadLine()
        if(!$id){throw "No router for $mode"}
        $server=Get-Process -Id $id
        $null=Confirm-Available
        $helper.StandardInput.WriteLine('load')
        $loading=$helper.StandardOutput.ReadLineAsync()
        do {$null=Confirm-Available} while(!$loading.IsCompleted)
        $pidLoaded=[int]$loading.Result
        if(!$pidLoaded){throw 'No model process'}
        $bytes=Get-DedicatedBytes @($pidLoaded)
        if($bytes -le 128MB){throw "Missing resident model for $mode"}
        $null=Confirm-Available
        $helper.StandardInput.WriteLine('exit')
        $releasedPort=[int]$helper.StandardOutput.ReadLine()
        if(!$helper.WaitForExit(15000) -or $helper.ExitCode -ne 0 -or !$releasedPort){throw "Failed $mode"}
        $null=Confirm-Available
        if(!$server.HasExited -or (Get-Process -Id $pidLoaded -ErrorAction SilentlyContinue) -or
            (Get-DedicatedBytes @($id,$pidLoaded)) -ne 0){throw "Resources remain after $mode"}
        @{mode=$mode;router=$id;child=$pidLoaded;loadedBytes=$bytes;exitCode=0;reboundPort=$releasedPort;remainingBytes=0}
    } finally {
        $helper.StandardInput.Close()
        if(!$helper.WaitForExit(5000)){$helper.Kill($true)}
    }
}
try {
    $held=$mutex.WaitOne([timespan]::FromSeconds($WaitSeconds))
    if (!$held){throw 'GPU mutex busy'}
    $end=[datetime]::UtcNow.AddSeconds($WaitSeconds)
    do {
        $state=Get-InklingGpuState
        if(!$state.Busy.Count){break}
        Write-Host "Waiting: $($state.Busy)"
        if([datetime]::UtcNow -ge $end){throw 'GPU busy'}
        Start-Sleep -Seconds 5
    }while($true)
    if($ExitOnly){
        $exits=foreach($mode in 'ctrl-c','cli'){
            if((Get-InklingGpuState).Busy.Count){throw 'GPU busy before exit test'}
            Test-LoadedExit $mode
        }
        @{exits=$exits;exeSha256=(Get-FileHash $Engine).Hash} | ConvertTo-Json -Depth 5 | Tee-Object "$log.json"
        return
    }
    $server=Start-Process -WindowStyle Hidden -PassThru -FilePath $Engine -RedirectStandardError $log -ArgumentList @(
        'router','--models-dir',('"{0}"' -f $Models),'--runtime-bin',('"{0}"' -f $Runtime),'--listen','127.0.0.1:0')
    for($i=0;$i -lt 150;$i++){
        if($server.HasExited){throw "Router failed: $log"}
        if((Get-Content $log -Raw) -match 'Web UI: (http://127.0.0.1:(\d+)/)'){
            $url=$Matches[1];$port=[int]$Matches[2];break
        }
        Start-Sleep -Milliseconds 100
    }
    if(!$url){throw 'No Web UI URL'}
    $info=[Diagnostics.ProcessStartInfo]::new('node')
    $info.UseShellExecute=$false
    $info.CreateNoWindow=$true
    $info.RedirectStandardInput=$true
    $info.RedirectStandardOutput=$true
    $info.ArgumentList.Add("$PSScriptRoot/test_lifecycle_ui.cjs")
    $info.ArgumentList.Add($url)
    $ui=[Diagnostics.Process]::Start($info)
    Wait-UI ready
    $records=@()
    $children=@()
    $baseline=Get-AdapterBytes
    $processBaseline=Get-DedicatedBytes @($server.Id)
    foreach($op in 'inkling','generate','stop','unload','qwen','inkling','qwen','shutdown'){
        $null=Confirm-Available
        $ui.StandardInput.WriteLine($op)
        Wait-UI $op
        if($op -eq 'shutdown' -and (!$server.WaitForExit(10000) -or $server.ExitCode -ne 0)){throw 'Router did not exit cleanly'}
        $childId=[int]([regex]::Matches((Get-Content $log -Raw),'action=start pid=(\d+)')[-1].Groups[1].Value)
        if($op -in 'inkling','qwen'){
            if(!$childId){throw 'Missing worker'}
            if($childId -in $children){
                if($released -or $childId -ne $children[-1]){throw 'Unexpected worker reuse'}
            }else{
            $children+=$childId
            }
        } elseif($childId -ne $children[-1]){throw 'Unexpected child replacement'}
        $released=$op -in 'unload','shutdown'
        for($i=0;$i -lt 15;$i++){
            $state=Confirm-Available
            $bytes=Get-DedicatedBytes ($children+@($server.Id))
            $adapter=Get-AdapterBytes
            $alive=@(Get-Process -Id $children -ErrorAction SilentlyContinue)
            if($released -and $bytes -le $processBaseline -and !$alive.Count -and $adapter -le ($baseline+128MB)){break}
            if(!$released -and $bytes -gt 128MB -and $alive.Count -eq 1 -and $alive[0].Id -eq $childId){break}
            Start-Sleep -Milliseconds 500
        }
        if($i -eq 15){throw "Process or VRAM mismatch: $op"}
        $records+=@{operation=$op;child=$childId;dedicatedBytes=$bytes;adapterBytes=$adapter;childrenAlive=$alive.Count}
    }
    $probe=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$port)
    $probe.Start();$probe.Stop()
    $times=@(Get-Content $log | Where-Object {$_ -match '^\{.*"model_ready"'} | ConvertFrom-Json)
    if($times.Count -ne 4){throw 'Expected four model starts'}
    foreach($row in $times){
        foreach($key in 'stop_prev_ms','spawn_to_ready_ms','total_switch_ms'){
            if($null -eq $row.$key -or $row.$key -lt 0){throw "Missing timing: $key"}
        }
    }
    @{operations=$records;switches=$times;port=$port;adapterBaseline=$baseline;processBaseline=$processBaseline;
      exitCode=$server.ExitCode;portRebound=$true;exeSha256=(Get-FileHash $Engine).Hash} | ConvertTo-Json -Depth 6 | Tee-Object "$log.json"
} finally {
    if($ui -and !$ui.HasExited){$ui.StandardInput.Close();if(!$ui.WaitForExit(3000)){$ui.Kill($true)}}
    if($server -and !$server.HasExited){$server.Kill();$server.WaitForExit()}
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
