$py='D:/Programe_Env/vla4060/Scripts/python.exe'
$deadline=(Get-Date).AddMinutes(50)
while((Get-Date) -lt $deadline){
    if((Test-Path runs/smol500/smol.csv) -and (Import-Csv runs/smol500/smol.csv).Count -eq 10){break}
    Start-Sleep -Seconds 20
}
foreach($k in 2,5){
    & $py rollout.py drawer22 act 20 $k 10 *> "runs/extra-$k.log"
    if($LASTEXITCODE -ne 0){throw "Rollout failed $k"}
}
& $py paired.py
