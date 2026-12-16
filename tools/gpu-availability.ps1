# Inspect memory and engine activity. Only known desktop clients are exempt.
function Get-InklingGpuState {
    param([int]$Runner=0)
    $processes=@(Get-CimInstance Win32_Process -ErrorAction Stop)
    $own=@{}
    if($Runner) {
        $own[$Runner]=$true
        do {
            $old=$own.Count
            foreach($p in $processes) {
                if($own.ContainsKey([int]$p.ParentProcessId)) { $own[[int]$p.ProcessId]=$true }
            }
        } while($old -ne $own.Count)
    }
    $desktop=@('chrome','msedge','dwm','csrss','explorer','msedgewebview2','AMDRSSrcExt')
    $byId=@{}
    $busy=@()
    foreach($p in $processes) {
        $id=[int]$p.ProcessId
        $byId[$id]=$p
        if($own.ContainsKey($id)) {continue}
        # Recognize older ROCm launchers while they are still running.
        $engine = $p.Name -eq 'omega-hip.exe' -or ($p.Name -like 'rocm-*.exe' -and $p.CommandLine -match '\s(serve(-inkling)?|generate\S*|forward-tokens|first-logits)\s')
        if(($engine -and $p.CommandLine -notmatch '\.json"?\s*$') -or
            $p.Name -match '^(llama-(bench|server|cli).*|ollama_llama_server|rocprof.*|amdclang\+\+|rustc)\.exe$') {
            $busy+="$($p.Name)($id)"
        }
    }
    $memory=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop)
    $engines=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -ErrorAction Stop)
    if(!$memory.Count -or !$engines.Count){throw 'GPU counters unavailable'}
    # A worker can start between the process snapshot and the counter reads.
    # Only attribute a new PID if its live ancestry leads back to the runner.
    if($Runner) {
        $later=@(Get-CimInstance Win32_Process -ErrorAction Stop)
        do {
            $old=$own.Count
            foreach($p in $later) {
                $id=[int]$p.ProcessId
                if(!$byId.ContainsKey($id) -and $own.ContainsKey([int]$p.ParentProcessId)) {
                    $own[$id]=$true
                    $byId[$id]=$p
                }
            }
        } while($old -ne $own.Count)
    }
    $owners=@()
    foreach($entry in @($memory | Where-Object DedicatedUsage -gt 0)+@($engines | Where-Object UtilizationPercentage -gt 0)) {
        if($entry.Name -notmatch 'pid_(\d+)_'){continue}
        $id=[int]$Matches[1]; $p=$byId[$id]
        $name=if($p){[IO.Path]::GetFileNameWithoutExtension($p.Name)}else{'unknown'}
        if($id -eq 4 -and $name -eq 'System'){continue}
        if($entry.DedicatedUsage -gt 128MB) { $owners+=@{id=$id;name=$name;dedicated=$entry.DedicatedUsage} }
        if($name -in $desktop -or $own.ContainsKey($id)){continue}
        if($entry.DedicatedUsage -gt 128MB -or $entry.UtilizationPercentage -gt 0){ $busy+="$name($id)" }
    }
    [pscustomobject]@{Busy=@($busy | Sort-Object -Unique);Owners=$owners}
}
