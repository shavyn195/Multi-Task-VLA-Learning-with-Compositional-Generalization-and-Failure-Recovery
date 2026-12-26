param([string]$Run='drawer22',[int]$Steps=10000)
$py='D:/Programe_Env/vla4060/Scripts/python.exe'
$deadline=(Get-Date).AddHours(3)
while(!(Test-Path data/base.safetensors)){
  if((Get-Date) -ge $deadline){throw 'Model download timeout'}
  Start-Sleep -Seconds 15
}
if(Test-Path "runs/$Run/smol.md"){throw 'Existing training log. Use a fresh run.'}
& $py -u smol.py $Run $Steps *> "runs/$Run-smol.log"
if($LASTEXITCODE -ne 0){throw 'SmolVLA training failed'}
foreach($k in 5,2,10){
  & $py rollout.py $Run smol 10 $k *> "runs/eval-smol-$k.log"
  if($LASTEXITCODE -ne 0){throw 'Rollout failed'}
  & $py report.py $Run
}
