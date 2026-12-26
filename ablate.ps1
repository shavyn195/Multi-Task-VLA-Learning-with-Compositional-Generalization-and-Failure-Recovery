param([string]$Run='drawer22')
$py='D:/Programe_Env/vla4060/Scripts/python.exe'
foreach($m in 'bc','flow','act'){
  foreach($k in 2,10){
    $csv="runs/$Run/$m-k$k-s0.csv"
    if((Test-Path $csv) -and (Import-Csv $csv).Count -eq 10){continue}
    & $py rollout.py $Run $m 10 $k *> "runs/eval-$m-$k.log"
    if($LASTEXITCODE -ne 0){Write-Warning "$m $k failed"}
  }
}
& $py report.py $Run
