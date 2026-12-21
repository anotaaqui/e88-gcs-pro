# Inicia o E88 GCS Pro (FastAPI/uvicorn, porta 8080 padrao).
# Uso:  .\iniciar_e88_gcs_pro.ps1 [-Porta 8080]
# Idempotente: se ja estiver rodando nesta porta, apenas reporta.
[CmdletBinding()]
param(
    [int]$Porta = 8080,
    [switch]$SemReload
)

$ErrorActionPreference = "Continue"
$App    = $PSScriptRoot
$Logs   = Join-Path $App "logs"
$PidFile = Join-Path $Logs "e88_gcs_pro.pid"
$OutLog  = Join-Path $Logs "e88_gcs_pro.out.log"
$ErrLog  = Join-Path $Logs "e88_gcs_pro.err.log"

New-Item -ItemType Directory -Force -Path $Logs | Out-Null

# Interpretador: venv do app se existir; senao o Python 3.13 global.
$Py = Join-Path $App ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "C:\Program Files\Python313\python.exe" }
if (-not (Test-Path $Py)) { throw "python nao encontrado: $Py" }

function Dono-DaPorta([int]$p) {
    $c = Get-NetTCPConnection -State Listen -LocalPort $p -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($c) { return [int]$c.OwningProcess }
    return $null
}

function E-DoNossoApp([int]$id) {
    $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue).CommandLine
    return ($cmd -like "*e88_gcs.server:app*")
}

$dono = Dono-DaPorta $Porta
if ($dono) {
    if (E-DoNossoApp $dono) {
        # Adota o processo que ja esta servindo (ex.: subido na mao).
        Set-Content -Path $PidFile -Value $dono -Encoding ASCII
        Write-Host "ja esta rodando: PID $dono na porta $Porta (http://127.0.0.1:$Porta)"
        return
    }
    throw "porta $Porta ocupada por outro processo (PID $dono); nada iniciado"
}

$argsList = @("-m", "uvicorn", "e88_gcs.server:app", "--app-dir", "src",
              "--host", "0.0.0.0", "--port", "$Porta")
if (-not $SemReload) { $argsList += "--reload" }

$proc = Start-Process -FilePath $Py -ArgumentList $argsList -WorkingDirectory $App `
    -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog `
    -WindowStyle Hidden -PassThru
Set-Content -Path $PidFile -Value $proc.Id -Encoding ASCII

$subiu = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    if (Dono-DaPorta $Porta) { $subiu = $true; break }
    if ($proc.HasExited) { break }
}
if (-not $subiu) {
    throw "uvicorn nao abriu a porta $Porta (log: $ErrLog)"
}
Write-Host "iniciado: PID $($proc.Id) em http://127.0.0.1:$Porta (logs em $Logs)"
