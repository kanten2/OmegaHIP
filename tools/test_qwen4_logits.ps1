# PowerShell 7. Run from the development root. No server or port is needed.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$RuntimeBin,
    [Parameter(Mandatory)][string]$IQ4Shard1,
    [Parameter(Mandatory)][string]$IQ3Shard1,
    [Parameter(Mandatory)][string]$Draft,
    [Parameter(Mandatory)][string]$Release,
    [string]$Audit='target/p20-logits/omega-hip.exe',
    [string]$Out='decode-v017-phase20-logits.json'
)
$ErrorActionPreference='Stop'
$env:PYTHONDONTWRITEBYTECODE='1'
. "$PSScriptRoot/gpu-availability.ps1"
if(Test-Path -LiteralPath $Out){throw "Refusing to overwrite $Out"}
$r=(New-Item -ItemType Directory "target/q4-logits-$([guid]::NewGuid())").FullName
Write-Host "Test directory $r"
$src=Get-Content "$PSScriptRoot/qwen4-logits-prompts.json" -Raw | ConvertFrom-Json
$cases=[Collections.Generic.List[object]]::new()
foreach($key in '9707','numbers','japanese','code','seasons','long',2047,2048,2049,2501,4081){
    $ids=if($key -is [int]){(@($src.long)*4)[0..($key-1)]}else{$src.$key}
    $n=if($key -eq 4081){16}elseif($key -is [int]){24}else{64}
    $cases.Add(@(@($ids),$n))
}
$cases|ConvertTo-Json -Depth 8|Set-Content "$r/cases.json" -Encoding utf8NoBOM
$exe=@{audit=(Resolve-Path -LiteralPath $Audit).Path;release=(Resolve-Path -LiteralPath $Release).Path}
$sha=@{audit=(Get-FileHash $exe.audit).Hash;release=(Get-FileHash $exe.release).Hash}
if($sha.audit -eq $sha.release){throw 'Expected separate audit and release builds'}
$draftPath=(Resolve-Path -LiteralPath $Draft).Path
$runtime=(Resolve-Path -LiteralPath $RuntimeBin).Path
$meta=@{binaries=$sha;draft=[IO.Path]::GetFileName($draftPath);runs=@{};models=@{};started_utc=[DateTime]::UtcNow.ToString('o')}
$mutex=[Threading.Mutex]::new($false,'Local\Inkling-RX7900XTX')
try{$held=$mutex.WaitOne(60000)}catch [Threading.AbandonedMutexException]{$held=$true}
if(!$held){throw 'GPU mutex busy'}
try {
    foreach($quant in 'IQ4_XS','IQ3_XXS'){
        $first=if($quant -eq 'IQ4_XS'){$IQ4Shard1}else{$IQ3Shard1}
        $first=(Resolve-Path -LiteralPath $first).Path
        if([IO.Path]::GetFileName($first) -ne "Qwen4-35B-A3B-UD-$quant-00001-of-00002.gguf"){throw "Unexpected $quant shard"}
        $paths=@($first,($first -replace '00001-of-00002.gguf$','00002-of-00002.gguf'))
        $meta.models[$quant]=@($paths | ForEach-Object {(Get-Item -LiteralPath $_).Name})
        foreach($mode in 'm1','df','sync','release','rollback'){
            $kind=if($mode -in 'release','rollback'){'release'}else{'audit'}
            $label="$quant-$mode"
            $dir=(New-Item -ItemType Directory "$r/$label").FullName
            $pi=[Diagnostics.ProcessStartInfo]::new($exe[$kind])
            $pi.UseShellExecute=$false
            $pi.CreateNoWindow=$true
            $pi.RedirectStandardOutput=$true
            $pi.RedirectStandardError=$true
            foreach($a in @('generate-qwen4',$runtime,'1','9707')+$paths){$pi.ArgumentList.Add($a)}
            $e=$pi.Environment
            foreach($key in @($e.Keys)){
                if($key -match '^(QWEN4_|INKLING_SPEC_|INKLING_AUTOCONFIG|OMEGA_)'){[void]$e.Remove($key)}
            }
            foreach($key in 'HC_FUSED','MOE_WAVE','GQA_PARALLEL','PREFILL_FAST'){$e["QWEN4_$key"]='1'}
            $e['QWEN4_MTP']='0'
            $e['QWEN4_TEST_CASES']="$r/cases.json"
            if($kind -eq 'audit'){$e['QWEN4_LOGITS']=$dir}
            if($mode -ne 'm1'){$e['QWEN4_DFLASH_GGUF']=$draftPath}
            if($mode -eq 'sync'){
                $e['QWEN4_DFLASH_VERIFY_GRAPH']='0'
                $e['QWEN4_P20_PINNED_READ']='0'
                $e['QWEN4_DFLASH_PINNED_IO']='0'
            }
            if($mode -eq 'rollback'){$e['QWEN4_PHASE20']='0'}
            $discarded=0
            do {
                if((Get-FileHash $exe[$kind]).Hash -ne $sha[$kind]){throw 'Binary changed'}
                do {
                    $busy=(Get-InklingGpuState).Busy
                    if($busy.Count){Write-Host "Waiting $busy"; Start-Sleep 5}
                }while($busy.Count)
                $p=[Diagnostics.Process]::Start($pi)
                try {
                    $err=$p.StandardError.ReadToEndAsync()
                    $outText=$p.StandardOutput.ReadToEndAsync()
                    $bad=@()
                    $checks=0
                    $peak=0L
                    do {
                        $state=Get-InklingGpuState -Runner $p.Id
                        $bad+=@($state.Busy)
                        $checks++
                        foreach($o in $state.Owners){
                            if($o.id -eq $p.Id){$peak=[math]::Max($peak,[long]$o.dedicated)}
                        }
                    }while(!$p.WaitForExit(250))
                    $p.WaitForExit()
                    $err.Result | Set-Content "$dir/stderr.txt"
                    $outText.Result | Set-Content "$dir/report.json"
                    if($p.ExitCode -ne 0){throw $err.Result}
                    if(!$peak){throw 'Missing VRAM sample'}
                }finally{
                    if(!$p.HasExited){$p.Kill($true);$p.WaitForExit()}
                    $p.Dispose()
                }
                if($bad.Count){$discarded++;Write-Host "Discard $label $bad";Start-Sleep 3}
            }while($bad.Count)
            $meta.runs[$label]=@{checks=$checks;peak_bytes=$peak;discarded=$discarded}
            Write-Host "$label complete"
        }
    }
}finally{$mutex.ReleaseMutex();$mutex.Dispose()}
$meta | ConvertTo-Json -Depth 8 | Set-Content "$r/meta.json"
python -B -X utf8 "$PSScriptRoot/check_qwen4_logits.py" $r $Out
if($LASTEXITCODE){throw "Comparison failed; retained dumps in $r"}
foreach($label in $meta.runs.Keys){
    foreach($i in 0..($cases.Count-1)){
        $file=Join-Path $r "$label/$i.bin"
        if(Test-Path -LiteralPath $file){Remove-Item -LiteralPath $file}
    }
}
