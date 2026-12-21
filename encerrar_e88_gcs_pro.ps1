# Encerra o E88 GCS Pro (uvicorn da porta 8080 padrao).
# Uso:  .\encerrar_e88_gcs_pro.ps1 [-Porta 8080]
# Para apenas o processo do nosso app (pidfile ou dono da porta), com a
# arvore inteira dele (uvicorn --reload tem filho). Idempotente.
[CmdletBinding()]
param(
    [int]$Porta = 8080
)

$ErrorActionPreference = "Continue"
$App     = $PSScriptRoot
$PidFile = Join-Path $App "logs\e88_gcs_pro.pid"

function E-DoNossoApp([int]$id) {
    $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue).CommandLine
    return ($cmd -like "*e88_gcs.server:app*")
}

$alvos = @()

# 1) PID do pidfile (se vivo e sendo o nosso app)
if (Test-Path $PidFile) {
    $pidSalvo = 0
    try { $pidSalvo = [int]((Get-Content $PidFile -Raw).Trim()) } catch {}
    if ($pidSalvo -gt 0 -and (Get-Process -Id $pidSalvo -ErrorAction SilentlyContinue)) {
        if (E-DoNossoApp $pidSalvo) { $alvos += $pidSalvo }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# 2) Dono atual da porta, se for o nosso app
$conexao = Get-NetTCPConnection -State Listen -LocalPort $Porta -ErrorAction SilentlyContinue |
    Select-Object -First 1
if ($conexao -and ([int]$conexao.OwningProcess) -notin $alvos) {
    if (E-DoNossoApp ([int]$conexao.OwningProcess)) { $alvos += [int]$conexao.OwningProcess }
}

if (-not $alvos) {
    Write-Host "nada estava rodando na porta $Porta"
    return
}

foreach ($id in $alvos) {
    & taskkill.exe /PID $id /T /F 2>$null | Out-Null
    Write-Host "encerrado: PID $id (com a arvore dele)"
}

for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Milliseconds 300
    if (-not (Get-NetTCPConnection -State Listen -LocalPort $Porta -ErrorAction SilentlyContinue)) { break }
}
if (Get-NetTCPConnection -State Listen -LocalPort $Porta -ErrorAction SilentlyContinue) {
    Write-Warning "a porta $Porta ainda esta ocupada apos o encerramento"
} else {
    Write-Host "porta $Porta livre"
}
