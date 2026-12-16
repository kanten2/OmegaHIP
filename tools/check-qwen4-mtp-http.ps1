param(
    [Parameter(Mandatory)][string]$RuntimeBin,
    [Parameter(Mandatory)][string]$Shard1,
    [string]$Engine='target/release/omega-hip.exe',
    [switch]$TestDefault
)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/gpu-availability.ps1"
$mutex=[Threading.Mutex]::new($false,'Local\Inkling-RX7900XTX')
$held=$false
try {
    try{$held=$mutex.WaitOne(60000)}catch [Threading.AbandonedMutexException]{$held=$true}
    if(!$held){throw 'GPU mutex busy'}
    for($trial=0;$trial -lt 4;$trial++){
        $out=(New-Item -ItemType Directory -Path "target/mtp-http-$([guid]::NewGuid())").FullName
        Write-Host $out
        $info=[Diagnostics.ProcessStartInfo]::new('python')
        $info.UseShellExecute=$false
        $info.CreateNoWindow=$true
        $info.RedirectStandardInput=$true
        $info.RedirectStandardOutput=$true
        foreach($arg in @('-X','utf8',"$PSScriptRoot/check_qwen4_mtp_http.py",$Engine,$Shard1,$RuntimeBin,$out)){
            $info.ArgumentList.Add([string]$arg)
        }
        if($TestDefault){$info.ArgumentList.Add('--test-default')}
        while(($g=Get-InklingGpuState).Busy.Count){
            Write-Host "Waiting for $($g.Busy)"
            Start-Sleep -Seconds 4
        }
        $runner=[Diagnostics.Process]::Start($info)
        $checks=0
        $exclude=$false
        try {
            while(!$runner.HasExited){
                $next=$runner.StandardOutput.ReadLineAsync()
                do{
                    $g=Get-InklingGpuState -Runner $runner.Id
                    $checks++
                    if($g.Busy.Count){Write-Host "Excluded $($g.Busy)";$exclude=$true;break}
                }while(!$next.Wait(120))
                if($exclude -or !$next.Result){break}
                Write-Host $next.Result
                $runner.StandardInput.WriteLine('go')
            }
            if($exclude){continue}
            if(!$runner.WaitForExit(15000) -or $runner.ExitCode -or !(Test-Path "$out/passed.json")){throw 'HTTP verification failed'}
            @{checks=$checks;binary=(Get-FileHash $Engine).Hash} | ConvertTo-Json | Set-Content "$out/verified.json"
            Write-Host "HTTP verification passed ($checks checks)"
            return
        }finally{if(!$runner.HasExited){$runner.Kill($true);$runner.WaitForExit()}}
    }
    throw 'Repeated contention'
}finally{
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
