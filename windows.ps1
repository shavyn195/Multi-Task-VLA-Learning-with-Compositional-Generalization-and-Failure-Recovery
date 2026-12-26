$ErrorActionPreference='Stop'
$lib='D:/Programe_Env/vla4060/Lib/site-packages'
Copy-Item "$lib/mujoco/mujoco.dll" "$lib/robosuite/utils/"
$f="$lib/robosuite/macros.py"
(Get-Content $f -Raw).Replace('MUJOCO_GPU_RENDERING = True','MUJOCO_GPU_RENDERING = False') | Set-Content $f
