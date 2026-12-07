# Download BigEarthNet v2.0 (reBEN) from Zenodo on Windows. Total ~118 GB.
# Mirror of scripts/download_bigearthnet_v2.sh. Uses Windows-bundled curl.exe and
# tar.exe (bsdtar with libzstd), so no extra dependencies are needed on Win10/11.
#
# Usage:
#   $env:SPECTRALCLIP_DATA_DIR = 'D:\spectralclip_data'
#   .\scripts\download_bigearthnet_v2.ps1
#
# IMPORTANT: this file is ASCII-only on purpose. Windows PowerShell 5.1 mis-parses
# non-ASCII characters such as em-dashes when the file is saved without a UTF-8
# BOM, which crashed an earlier version of this script with cryptic syntax errors.

$ErrorActionPreference = 'Stop'

$dataRoot = if ($env:SPECTRALCLIP_DATA_DIR) {
    Join-Path $env:SPECTRALCLIP_DATA_DIR 'bigearthnet_v2'
} else {
    Join-Path $HOME 'spectralCLIP_data\bigearthnet_v2'
}
$zenodo = 'https://zenodo.org/records/10891137/files'

if (-not (Test-Path $dataRoot)) {
    New-Item -ItemType Directory -Path $dataRoot | Out-Null
}
Set-Location $dataRoot
Write-Host "Data root: $dataRoot"

$files = @(
    'BigEarthNet-S1.tar.zst',
    'BigEarthNet-S2.tar.zst',
    'Reference_Maps.tar.zst',
    'metadata.parquet',
    'metadata_for_patches_with_snow_cloud_or_shadow.parquet'
)

# Sizes and MD5s from the Zenodo record API (https://zenodo.org/api/records/10891137).
# Size is checked on every run because it costs nothing and catches the failure
# mode that actually happens - a download interrupted mid-stream. MD5 has to read
# all 118 GB, so it is opt-in: set $env:VERIFY_MD5 = '1' when you need it on record.
$sizes = @{
    'BigEarthNet-S1.tar.zst'                                = 54439153171
    'BigEarthNet-S2.tar.zst'                                = 63251710377
    'Reference_Maps.tar.zst'                                = 282391301
    'metadata.parquet'                                      = 3616349
    'metadata_for_patches_with_snow_cloud_or_shadow.parquet' = 710162
}
$md5s = @{
    'BigEarthNet-S1.tar.zst'                                = 'a55eaa2cdf6a917e296bd6601ec1e348'
    'BigEarthNet-S2.tar.zst'                                = '2245ed2d1a93f6ce637d839bc856396e'
    'Reference_Maps.tar.zst'                                = '95d85a222fa983faddcac51a19f28917'
    'metadata.parquet'                                      = '55687065e77b6d0b0f1ff604a6e7b49c'
    'metadata_for_patches_with_snow_cloud_or_shadow.parquet' = 'fe31856f4986d446c9468b59d6387c91'
}

# Always invoke curl with `-C -` so we transparently handle three cases:
#   - missing file  -> download from 0
#   - partial file  -> resume from current offset
#   - complete file -> curl reports nothing-to-do (exit 0 or 33)
# Wrap each file in an outer retry loop so we survive Zenodo's mid-stream TLS
# drops (curl --retry alone does not retry on Schannel close_notify failures).
$maxOuterRetries = 20

foreach ($f in $files) {
    for ($attempt = 1; $attempt -le $maxOuterRetries; $attempt++) {
        if (Test-Path $f) {
            $mb = [math]::Round((Get-Item $f).Length / 1MB, 1)
            Write-Host ("[{0}] attempt {1}: have {2} MB locally, asking curl to resume" -f $f, $attempt, $mb)
        } else {
            Write-Host ("[{0}] attempt {1}: starting fresh" -f $f, $attempt)
        }
        & curl.exe -L -O --fail `
            --retry 10 --retry-delay 15 --retry-all-errors `
            --connect-timeout 60 --keepalive-time 30 `
            --speed-limit 1024 --speed-time 120 `
            -C - "$zenodo/$f"
        $code = $LASTEXITCODE
        # Exit 33 means "resume not possible", which on a fully-downloaded file
        # just means there is nothing left to fetch.
        if ($code -eq 0 -or $code -eq 33) {
            Write-Host ("[{0}] done (exit {1})" -f $f, $code)
            break
        }
        Write-Host ("[{0}] curl exited {1} on attempt {2}, sleeping 30s then retrying" -f $f, $code, $attempt)
        Start-Sleep -Seconds 30
        if ($attempt -eq $maxOuterRetries) {
            throw ("curl failed for {0} after {1} outer retries (last exit {2})" -f $f, $maxOuterRetries, $code)
        }
    }
}

# Verify what we downloaded before extracting: a truncated archive that reaches
# tar produces a confusing half-extracted tree instead of a clear error here.
foreach ($f in $files) {
    $actualSize = (Get-Item $f).Length
    if ($actualSize -ne $sizes[$f]) {
        throw ("[FAIL] {0} - size {1}, expected {2}. Delete it and re-run." -f $f, $actualSize, $sizes[$f])
    }
    if ($env:VERIFY_MD5 -eq '1') {
        $actualMd5 = (Get-FileHash -Path $f -Algorithm MD5).Hash.ToLower()
        if ($actualMd5 -ne $md5s[$f]) {
            throw ("[FAIL] {0} - md5 {1}, expected {2}. Delete it and re-run." -f $f, $actualMd5, $md5s[$f])
        }
        Write-Host ("[ ok ] {0} - size and md5 match Zenodo" -f $f)
    } else {
        Write-Host ("[ ok ] {0} - size matches Zenodo (set `$env:VERIFY_MD5 = '1' to also check md5)" -f $f)
    }
}

# Extract .tar.zst archives if not yet extracted. bsdtar (libarchive on Win10/11)
# auto-detects zstd compression, so a plain `tar -xf` works.
foreach ($f in @('BigEarthNet-S1.tar.zst', 'BigEarthNet-S2.tar.zst', 'Reference_Maps.tar.zst')) {
    $stem = $f -replace '\.tar\.zst$', ''
    if (Test-Path (Join-Path $dataRoot $stem)) {
        Write-Host ("[skip] {0} already extracted" -f $stem)
        continue
    }
    Write-Host ("[exct] {0} -> {1}/" -f $f, $stem)
    & tar.exe -xf $f
    if ($LASTEXITCODE -ne 0) {
        throw ("tar failed for {0} (exit {1})" -f $f, $LASTEXITCODE)
    }
}

Write-Host ("Done. Data root: {0}" -f $dataRoot)
$size = (Get-ChildItem $dataRoot -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("Size: {0:N1} GB" -f ($size / 1GB))
