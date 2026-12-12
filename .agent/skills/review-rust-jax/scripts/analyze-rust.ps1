[CmdletBinding()]
param()

Set-StrictMode -Version Latest

$originalErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Stop'
$scriptExitCode = 0
$locationPushed = $false
$environmentNames = @('GITNEXUS_HOME', 'GITNEXUS_STORAGE_PATH')
$environmentPresent = @{}
$environmentValues = @{}
$nativeExitCode = $null
$nativeOutputText = @()
$workspace = $null
$rootStorage = $null
$rustStorage = $null
$upstreamMetaPath = $null
$upstreamDbPath = $null
$receiptPath = $null
$receipt = [ordered]@{
  schema_version = 1
  status = 'not-started'
  started_at_utc = (Get-Date).ToUniversalTime().ToString('o')
  cli = $null
  arguments = @()
  workspace = $null
  rust_source = $null
  upstream_storage = $null
  rust_storage = $null
  native_exit_code = $null
}

function Resolve-CanonicalPath {
  param([Parameter(Mandatory = $true)][string]$Path)

  $resolved = Resolve-Path -LiteralPath $Path -ErrorAction Stop
  return [IO.Path]::GetFullPath($resolved.Path)
}

function Get-RequiredSha256 {
  param([Parameter(Mandatory = $true)][string]$Path)

  if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
    throw "Required file is missing: $Path"
  }
  return (Get-FileHash -LiteralPath $Path -Algorithm SHA256 -ErrorAction Stop).Hash
}

function Get-JsonStringField {
  param(
    [Parameter(Mandatory = $true)][string]$Json,
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Document
  )

  # Windows PowerShell 5.1 rejects metadata containing case-distinct keys
  # (for example `args` and `Args`). Parse only the identity fields needed by
  # this guard instead of using ConvertFrom-Json on the complete metadata.
  $pattern = '"' + [regex]::Escape($Name) + '"\s*:\s*"((?:\\.|[^"\\])*)"'
  $match = [regex]::Match($Json, $pattern)
  if (-not $match.Success) {
    throw "Field '$Name' is missing from $Document"
  }
  return $match.Groups[1].Value.Replace('\\', '\').Replace('\"', '"')
}

function Get-JsonNumberField {
  param(
    [Parameter(Mandatory = $true)][string]$Json,
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Document
  )

  $pattern = '"' + [regex]::Escape($Name) + '"\s*:\s*(-?\d+)'
  $match = [regex]::Match($Json, $pattern)
  if (-not $match.Success) {
    throw "Numeric field '$Name' is missing from $Document"
  }
  return [int64]$match.Groups[1].Value
}

function Write-Receipt {
  if ([string]::IsNullOrWhiteSpace($receiptPath)) {
    return
  }
  try {
    $receipt.completed_at_utc = (Get-Date).ToUniversalTime().ToString('o')
    $receipt.native_exit_code = $nativeExitCode
    ($receipt | ConvertTo-Json -Depth 8) | Set-Content -LiteralPath $receiptPath -Encoding UTF8
  }
  catch {
    Write-Warning ("Unable to write guard receipt '{0}': {1}" -f $receiptPath, $_.Exception.Message)
  }
}

foreach ($name in $environmentNames) {
  $item = Get-Item -LiteralPath ("Env:{0}" -f $name) -ErrorAction SilentlyContinue
  $environmentPresent[$name] = ($null -ne $item)
  $environmentValues[$name] = if ($null -ne $item) { $item.Value } else { $null }
}

try {
  $workspace = Resolve-CanonicalPath (Join-Path $PSScriptRoot '..\..\..\..')
  $rootStorage = Resolve-CanonicalPath (Join-Path $workspace '.gitnexus')
  $rustStorage = [IO.Path]::GetFullPath((Join-Path $rootStorage 'rust-jax'))
  $jaxSource = Resolve-CanonicalPath (Join-Path $workspace 'jax')

  if (-not (Test-Path -LiteralPath (Join-Path $workspace 'Cargo.toml') -PathType Leaf)) {
    throw "Resolved workspace is not the Rust workspace (Cargo.toml missing): $workspace"
  }
  if (-not (Test-Path -LiteralPath (Join-Path $workspace 'src') -PathType Container)) {
    throw "Resolved workspace is not the Rust workspace (src directory missing): $workspace"
  }
  if ([StringComparer]::OrdinalIgnoreCase.Equals($workspace, $jaxSource)) {
    throw "Refusing to index: resolved Rust workspace is the upstream jax source"
  }
  if ([StringComparer]::OrdinalIgnoreCase.Equals($rustStorage, $rootStorage)) {
    throw "Refusing to index: canonical Rust storage resolves to the upstream root storage"
  }
  if ([StringComparer]::OrdinalIgnoreCase.Equals($rustStorage, [IO.Path]::GetFullPath($workspace))) {
    throw "Refusing to index: Rust storage resolves to the source workspace"
  }

  $upstreamMetaPath = Join-Path $rootStorage 'meta.json'
  $upstreamDbPath = Join-Path $rootStorage 'lbug'
  $rustMetaPath = Join-Path $rustStorage 'meta.json'
  $registryPath = Join-Path $rootStorage 'registry.json'
  $receiptPath = Join-Path $rustStorage 'analyze-rust-guard.last.json'

  $upstreamMetaBefore = Get-Content -LiteralPath $upstreamMetaPath -Raw -ErrorAction Stop
  $upstreamMetaHashBefore = Get-RequiredSha256 $upstreamMetaPath
  $upstreamDbHashBefore = Get-RequiredSha256 $upstreamDbPath
  $upstreamRepoBefore = Get-JsonStringField $upstreamMetaBefore 'repoPath' $upstreamMetaPath
  $upstreamStorageBefore = Get-JsonStringField $upstreamMetaBefore 'storagePath' $upstreamMetaPath
  $upstreamCommitBefore = Get-JsonStringField $upstreamMetaBefore 'lastCommit' $upstreamMetaPath
  $expectedCommit = 'f89b64d60e936e8612f15d8d5dd0c0003d5007fb'

  if (-not [StringComparer]::OrdinalIgnoreCase.Equals($upstreamRepoBefore, $jaxSource)) {
    throw "Upstream root metadata points at '$upstreamRepoBefore', not '$jaxSource'"
  }
  if (-not [StringComparer]::OrdinalIgnoreCase.Equals($upstreamStorageBefore, $rootStorage)) {
    throw "Upstream root metadata storage is '$upstreamStorageBefore', not '$rootStorage'"
  }
  if ($upstreamCommitBefore -ne $expectedCommit) {
    throw "Upstream root metadata commit '$upstreamCommitBefore' is not the pinned baseline '$expectedCommit'"
  }

  $command = Get-Command gitnexus.cmd -CommandType Application -ErrorAction Stop
  $cliPath = $command.Source
  if ([string]::IsNullOrWhiteSpace($cliPath)) {
    $cliPath = $command.Path
  }
  if ([string]::IsNullOrWhiteSpace($cliPath)) {
    throw 'Unable to resolve the installed gitnexus.cmd executable'
  }

  $cliArguments = @(
    'analyze',
    $workspace,
    '--name', 'rust-jax',
    '--skip-git',
    '--index-only',
    '--skip-fts',
    '--skip-skills',
    '--skip-agents-md',
    '--workers', '2',
    '--force'
  )

  $receipt.cli = $cliPath
  $receipt.arguments = $cliArguments
  $receipt.workspace = $workspace
  $receipt.rust_source = $workspace
  $receipt.upstream_storage = $rootStorage
  $receipt.rust_storage = $rustStorage
  $receipt.upstream_meta_sha256_before = $upstreamMetaHashBefore
  $receipt.upstream_lbug_sha256_before = $upstreamDbHashBefore

  $env:GITNEXUS_HOME = $rootStorage
  $env:GITNEXUS_STORAGE_PATH = $rustStorage
  if (-not (Test-Path -LiteralPath $rustStorage -PathType Container)) {
    New-Item -ItemType Directory -Path $rustStorage -Force | Out-Null
  }

  Push-Location -LiteralPath $workspace
  $locationPushed = $true
  $nativeErrorActionPreference = $ErrorActionPreference
  try {
    # Native stderr is intentionally merged and printed. The native exit code
    # is read immediately; PowerShell's $? is not used as a substitute.
    $ErrorActionPreference = 'Continue'
    $nativeOutput = @(& $cliPath @cliArguments 2>&1)
    $nativeExitCode = [int]$LASTEXITCODE
  }
  finally {
    $ErrorActionPreference = $nativeErrorActionPreference
  }
  $nativeOutputText = @($nativeOutput | ForEach-Object { $_.ToString() })
  foreach ($line in $nativeOutputText) {
    Write-Output $line
  }
  if ($nativeExitCode -ne 0) {
    throw "gitnexus analyze failed with native exit code $nativeExitCode; the Rust index was not accepted"
  }

  if (-not (Test-Path -LiteralPath $rustMetaPath -PathType Leaf)) {
    throw "gitnexus analyze returned success but Rust metadata is missing: $rustMetaPath"
  }
  $rustMeta = Get-Content -LiteralPath $rustMetaPath -Raw -ErrorAction Stop
  $rustRepo = Get-JsonStringField $rustMeta 'repoPath' $rustMetaPath
  $rustStorageFromMeta = Get-JsonStringField $rustMeta 'storagePath' $rustMetaPath
  $rustRetention = Get-JsonStringField $rustMeta 'contentRetention' $rustMetaPath
  $rustFiles = Get-JsonNumberField $rustMeta 'files' $rustMetaPath
  $rustNodes = Get-JsonNumberField $rustMeta 'nodes' $rustMetaPath
  if (-not [StringComparer]::OrdinalIgnoreCase.Equals($rustRepo, $workspace)) {
    throw "Rust metadata repoPath '$rustRepo' does not match workspace '$workspace'"
  }
  if (-not [StringComparer]::OrdinalIgnoreCase.Equals($rustStorageFromMeta, $rustStorage)) {
    throw "Rust metadata storagePath '$rustStorageFromMeta' does not match canonical Rust slot '$rustStorage'"
  }
  if ($rustRetention -ne 'full' -or $rustFiles -le 0 -or $rustNodes -le 0) {
    throw "Rust metadata is incomplete (retention=$rustRetention, files=$rustFiles, nodes=$rustNodes)"
  }

  # Windows PowerShell 5.1 can wrap a top-level JSON array as one nested
  # object; enumerate it explicitly before selecting aliases.
  $registry = @(Get-Content -LiteralPath $registryPath -Raw -ErrorAction Stop | ConvertFrom-Json | ForEach-Object { $_ })
  $rustAliases = @($registry | Where-Object { $_.name -eq 'rust-jax' })
  $jaxAliases = @($registry | Where-Object { $_.name -eq 'jax' })
  if ($rustAliases.Count -ne 1) {
    throw "Registry must contain exactly one rust-jax alias; found $($rustAliases.Count)"
  }
  if ($jaxAliases.Count -ne 1) {
    throw "Registry must contain exactly one jax alias; found $($jaxAliases.Count)"
  }
  if (-not [StringComparer]::OrdinalIgnoreCase.Equals($rustAliases[0].path, $workspace) -or
      -not [StringComparer]::OrdinalIgnoreCase.Equals($rustAliases[0].storagePath, $rustStorage)) {
    throw 'Registry rust-jax alias does not point to the canonical Rust workspace/storage slot'
  }
  if (-not [StringComparer]::OrdinalIgnoreCase.Equals($jaxAliases[0].path, $jaxSource) -or
      -not [StringComparer]::OrdinalIgnoreCase.Equals($jaxAliases[0].storagePath, $rootStorage)) {
    throw 'Registry jax alias no longer points to the upstream source/root storage'
  }

  $upstreamMetaHashAfter = Get-RequiredSha256 $upstreamMetaPath
  $upstreamDbHashAfter = Get-RequiredSha256 $upstreamDbPath
  if ($upstreamMetaHashAfter -ne $upstreamMetaHashBefore) {
    throw 'Upstream root meta.json changed during Rust indexing; refusing success'
  }
  if ($upstreamDbHashAfter -ne $upstreamDbHashBefore) {
    throw 'Upstream root lbug database changed during Rust indexing; refusing success'
  }

  $receipt.upstream_meta_sha256_after = $upstreamMetaHashAfter
  $receipt.upstream_lbug_sha256_after = $upstreamDbHashAfter
  $receipt.rust_metadata = [ordered]@{
    repoPath = $rustRepo
    storagePath = $rustStorageFromMeta
    contentRetention = $rustRetention
    files = $rustFiles
    nodes = $rustNodes
  }
  $receipt.status = 'passed'
  Write-Receipt
  Write-Output ("Rust GitNexus guard passed: storage={0}; files={1}; nodes={2}; upstream root unchanged" -f $rustStorageFromMeta, $rustFiles, $rustNodes)
}
catch {
  $scriptExitCode = 1
  $receipt.status = 'failed'
  $receipt.error = $_.Exception.Message
  Write-Receipt
  Write-Error ("Rust GitNexus guard failed: {0}" -f $_.Exception.Message)
}
finally {
  if ($locationPushed) {
    Pop-Location -ErrorAction SilentlyContinue
  }
  foreach ($name in $environmentNames) {
    try {
      if ($environmentPresent[$name]) {
        Set-Item -LiteralPath ("Env:{0}" -f $name) -Value $environmentValues[$name]
      }
      else {
        Remove-Item -LiteralPath ("Env:{0}" -f $name) -ErrorAction SilentlyContinue
      }
    }
    catch {
      $scriptExitCode = 1
      Write-Error ("Unable to restore process environment variable {0}: {1}" -f $name, $_.Exception.Message)
    }
  }
  $ErrorActionPreference = $originalErrorActionPreference
}

if ($scriptExitCode -ne 0) {
  exit $scriptExitCode
}
