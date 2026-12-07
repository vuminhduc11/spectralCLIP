#!/usr/bin/env bash
# Download BigEarthNet v2.0 (reBEN) from Zenodo. Total ~118 GB.
# Run on the workstation, not the laptop.
#
# Usage: SPECTRALCLIP_DATA_DIR=/workspace/data bash scripts/download_bigearthnet_v2.sh

set -euo pipefail

DATA_ROOT="${SPECTRALCLIP_DATA_DIR:-$HOME/spectralCLIP_data}/bigearthnet_v2"
ZENODO_RECORD="https://zenodo.org/records/10891137/files"
mkdir -p "$DATA_ROOT"
cd "$DATA_ROOT"

# Official BigEarthNet v2.0 archives. See https://zenodo.org/records/10891137
# for the authoritative list; if Zenodo changes filenames update here.
FILES=(
    "BigEarthNet-S1.tar.zst"
    "BigEarthNet-S2.tar.zst"
    "Reference_Maps.tar.zst"
    "metadata.parquet"
    "metadata_for_patches_with_snow_cloud_or_shadow.parquet"
)

# Sizes and MD5s from the Zenodo record API (https://zenodo.org/api/records/10891137).
# Size is checked on every run because it costs nothing and catches the failure
# mode that actually happens — a download interrupted mid-stream. MD5 has to read
# all 118 GB, so it is opt-in: run with VERIFY_MD5=1 when you need it on record.
declare -A SIZES=(
    ["BigEarthNet-S1.tar.zst"]=54439153171
    ["BigEarthNet-S2.tar.zst"]=63251710377
    ["Reference_Maps.tar.zst"]=282391301
    ["metadata.parquet"]=3616349
    ["metadata_for_patches_with_snow_cloud_or_shadow.parquet"]=710162
)
declare -A MD5S=(
    ["BigEarthNet-S1.tar.zst"]=a55eaa2cdf6a917e296bd6601ec1e348
    ["BigEarthNet-S2.tar.zst"]=2245ed2d1a93f6ce637d839bc856396e
    ["Reference_Maps.tar.zst"]=95d85a222fa983faddcac51a19f28917
    ["metadata.parquet"]=55687065e77b6d0b0f1ff604a6e7b49c
    ["metadata_for_patches_with_snow_cloud_or_shadow.parquet"]=fe31856f4986d446c9468b59d6387c91
)

# Always invoke curl with `-C -` so partial files resume instead of being
# silently skipped (the earlier `[[ -f $f ]] && skip` treated a 174 MB partial
# of a 50 GB file as complete). An outer loop wraps curl's own --retry so we
# survive mid-stream TLS drops, which Zenodo emits semi-regularly during
# multi-hour downloads.
MAX_OUTER_RETRIES=20
for f in "${FILES[@]}"; do
    for attempt in $(seq 1 $MAX_OUTER_RETRIES); do
        if [[ -f "$f" ]]; then
            echo "[$f] attempt $attempt — have $(du -h "$f" | cut -f1) locally, asking curl to resume"
        else
            echo "[$f] attempt $attempt — starting fresh"
        fi
        set +e
        # --retry-all-errors covers non-HTTP errors like a mid-stream TLS drop
        # ("schannel/openssl: server closed abruptly"). --speed-limit/time
        # forces curl to bail out and retry if throughput stalls below 1 KB/s
        # for two minutes.
        curl -L -O --fail \
            --retry 10 --retry-delay 15 --retry-all-errors \
            --connect-timeout 60 --keepalive-time 30 \
            --speed-limit 1024 --speed-time 120 \
            -C - "$ZENODO_RECORD/$f"
        code=$?
        set -e
        if [[ $code -eq 0 || $code -eq 33 ]]; then
            echo "[$f] done (exit $code)"
            break
        fi
        echo "[$f] curl exited $code on attempt $attempt — sleeping 30s then retrying" >&2
        sleep 30
        if [[ $attempt -eq $MAX_OUTER_RETRIES ]]; then
            echo "curl failed for $f after $MAX_OUTER_RETRIES outer retries (last exit $code)" >&2
            exit $code
        fi
    done
done

# Verify what we downloaded before extracting: a truncated archive that reaches
# tar produces a confusing half-extracted tree instead of a clear error here.
for f in "${FILES[@]}"; do
    actual_size=$(stat -c%s "$f" 2>/dev/null || stat -f%z "$f")
    if [[ "$actual_size" != "${SIZES[$f]}" ]]; then
        echo "[FAIL] $f — size $actual_size, expected ${SIZES[$f]}. Delete it and re-run." >&2
        exit 1
    fi
    if [[ "${VERIFY_MD5:-0}" == "1" ]]; then
        actual_md5=$(md5sum "$f" | cut -d' ' -f1)
        if [[ "$actual_md5" != "${MD5S[$f]}" ]]; then
            echo "[FAIL] $f — md5 $actual_md5, expected ${MD5S[$f]}. Delete it and re-run." >&2
            exit 1
        fi
        echo "[ ok ] $f — size and md5 match Zenodo"
    else
        echo "[ ok ] $f — size matches Zenodo (set VERIFY_MD5=1 to also check md5)"
    fi
done

# Decompress .tar.zst archives if they have not been extracted yet.
for f in BigEarthNet-S1.tar.zst BigEarthNet-S2.tar.zst Reference_Maps.tar.zst; do
    stem="${f%.tar.zst}"
    if [[ -d "$DATA_ROOT/$stem" ]]; then
        echo "[skip] $stem already extracted"
        continue
    fi
    echo "[exct] $f -> $stem/"
    tar --use-compress-program=unzstd -xf "$f"
done

echo "Done. Data root: $DATA_ROOT"
du -sh "$DATA_ROOT"
