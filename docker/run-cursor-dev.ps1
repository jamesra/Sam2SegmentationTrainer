<#
.SYNOPSIS
  Run the SAM2 trainer cursor-dev Compose service (run-phase counterpart to docker-build.ps1).

.DESCRIPTION
  Starts docker/compose.cursor-dev.yaml service cursor-dev with the path-B CIFS override
  so //192.168.0.199/Data/Volumes is mounted at /storage4. This is separate from image
  build so NAS credentials and host bind paths never enter docker build.

  Requires docker/.env (hardlink or copy of D:\Docker\Run\sam2-dev\.env) for Compose
  substitution of NORNIR_NET_MOUNTS_DIR_HOST and NORNIR_NET_CREDS_DIR_HOST. Those dirs
  must exist (reuse Nornir's nornir-dev net-mounts; do not copy .cred files into git).

.PARAMETER Modality
  Required. TEM or SEM. Layers <Modality>.env (D:\Docker\Run\sam2-dev\<Modality>.env, else
  docker\<Modality>.env) over docker/.env: data mirror, output folder and checkpoint root for
  that modality. If a trainer of the other modality is running (shared ports) it asks whether to
  replace it: Yes stops that container first, No leaves it and exits.

  The container is the lasting sam2-trainer-cursor-dev-1 (`compose up -d`, TensorBoard on host 8060), not a
  throwaway `run --rm` one: open a shell with docker exec or Attach to Running Container. It has no restart policy,
  so it stays down after a reboot until this script runs again (a resume is deliberate).

.PARAMETER RemainingArgs
  A command to run in the container afterwards (`compose exec cursor-dev <args>`).
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('TEM', 'SEM')]
    [string]$Modality,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RemainingArgs
)

$ErrorActionPreference = 'Stop'

$DockerDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $DockerDir
$envFile = Join-Path $DockerDir '.env'
$exampleRel = 'docker/example.cursor-dev.run.env'

. (Join-Path $PSScriptRoot 'sam2-modality.ps1')

if (-not (Test-Path -LiteralPath $envFile)) {
    Write-Error @"
Missing $envFile (Compose substitution). Do:
  Copy $exampleRel to D:\Docker\Run\sam2-dev\.env
  New-Item -ItemType HardLink -Path docker\.env -Target D:\Docker\Run\sam2-dev\.env
"@
}

$mountsDir = Get-Sam2DotEnvValue -Path $envFile -Key 'NORNIR_NET_MOUNTS_DIR_HOST'
$credsDir = Get-Sam2DotEnvValue -Path $envFile -Key 'NORNIR_NET_CREDS_DIR_HOST'
if ([string]::IsNullOrWhiteSpace($mountsDir) -or [string]::IsNullOrWhiteSpace($credsDir)) {
    Write-Error "docker/.env must set NORNIR_NET_MOUNTS_DIR_HOST and NORNIR_NET_CREDS_DIR_HOST (see $exampleRel)."
}
if (-not (Test-Path -LiteralPath $mountsDir)) {
    Write-Error "NORNIR_NET_MOUNTS_DIR_HOST does not exist: $mountsDir"
}
if (-not (Test-Path -LiteralPath $credsDir)) {
    Write-Error "NORNIR_NET_CREDS_DIR_HOST does not exist: $credsDir"
}

$modalityEnv = Initialize-Sam2Modality -Modality $Modality -DockerDir $DockerDir

$composeFile = Join-Path $DockerDir 'compose.cursor-dev.yaml'
$composeFiles = @('-f', $composeFile)

$userRoot = $env:NORNIR_DOCKER_USER_ROOT
if ([string]::IsNullOrWhiteSpace($userRoot)) {
    $userRoot = 'D:\Docker'
}
$overrideFound = $false
foreach ($rel in @(
        'Run\sam2-dev\compose.net-mounts.override.yaml',
        'Run\nornir-dev\compose.net-mounts.override.yaml'
    )) {
    $override = Join-Path $userRoot $rel
    if (Test-Path -LiteralPath $override) {
        $composeFiles += @('-f', $override)
        Write-Host "Using net-mounts override: $override"
        $overrideFound = $true
        break
    }
}
if (-not $overrideFound) {
    Write-Error @"
Missing compose.net-mounts.override.yaml under $userRoot\Run\sam2-dev (preferred) or Run\nornir-dev.
Copy docker\example.compose.net-mounts.override.yaml to D:\Docker\Run\sam2-dev\compose.net-mounts.override.yaml
"@
}

Set-Location -LiteralPath $RepoRoot

$dockerCmd = Get-Command docker.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if ($dockerCmd) {
    Confirm-Sam2ReplaceOtherModality -DockerExe $dockerCmd.Source -Modality $Modality -StopOnConfirm
}

$composeArgs = @('compose') + $composeFiles + @('--env-file', $envFile, '--env-file', $modalityEnv)

Set-Sam2ActiveGalleryModality -DockerExe $dockerCmd.Source -Modality $Modality -EnvFile $envFile

# A running trainer of this modality is left alone: `up` would recreate it whenever the compose config changed,
# which interrupts any training in it. Otherwise `up -d` starts the existing container, or recreates it when its
# config or image changed (or it last ran the other modality).
$running = & docker @composeArgs ps --status running -q cursor-dev
if ($running) {
    Write-Host "cursor-dev is already running ($Modality); not recreated."
} else {
    $upArgs = $composeArgs + @('up', '-d', 'cursor-dev')
    Write-Host "docker $($upArgs -join ' ')"
    & docker @upArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($RemainingArgs) {
    $execArgs = $composeArgs + @('exec', 'cursor-dev') + $RemainingArgs
    Write-Host "docker $($execArgs -join ' ')"
    & docker @execArgs
    exit $LASTEXITCODE
}
Write-Host "Shell: docker exec -it sam2-trainer-cursor-dev-1 bash   (or Attach to Running Container). TensorBoard: http://127.0.0.1:8060"
exit 0
