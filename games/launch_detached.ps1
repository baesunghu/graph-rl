# Start a long job in its own hidden console so it keeps working after the shell (or the
# Claude session) that launched it ends. Usage:
#   powershell -File games/launch_detached.ps1 -Log results/x.log -- python -u script.py args...
param([Parameter(Mandatory=$true)][string]$Log, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Cmd)
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH
$exe = $Cmd[0]; $rest = $Cmd[1..($Cmd.Length - 1)] | % { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
$p = Start-Process -FilePath $exe -ArgumentList $rest -WorkingDirectory (Get-Location) -WindowStyle Hidden `
     -RedirectStandardOutput $Log -RedirectStandardError ($Log + ".err") -PassThru
"started pid $($p.Id)"
