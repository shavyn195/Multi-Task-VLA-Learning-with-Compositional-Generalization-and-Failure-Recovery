param([int]$Steps=10000)
$ErrorActionPreference='Stop'
$py='D:/Programe_Env/vla4060/Scripts/python.exe'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$run='drawer22'
for($i=1;$i -le 4;$i++){
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
    & $py -u smol.py $run $Steps --resume *> "runs/resume-$stamp.log"
    if($LASTEXITCODE -eq 0){break}
    if($i -eq 4){throw "Inspect runs/resume-$stamp.log"}
    Start-Sleep -Seconds 60
}
& $py report.py $run
foreach($k in 5,2,10){
    & $py rollout.py $run smol 10 $k *> "runs/eval-smol-$k.log"
    if($LASTEXITCODE -ne 0){throw "Rollout failed at $k"}
    & $py report.py $run
}
