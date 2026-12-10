$ErrorActionPreference = "Stop"

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$downloadUrl = "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip"
$zipPath = Join-Path $env:TEMP "CRC-VAL-HE-7K.zip"
$extractPath = Join-Path $projectRoot "data\CRC-VAL-HE-7K"

New-Item -ItemType Directory -Force -Path $extractPath | Out-Null
Write-Host "Downloading CRC-VAL-HE-7K..."
Invoke-WebRequest -Uri $downloadUrl -OutFile $zipPath
Write-Host "Extracting..."
Expand-Archive -Path $zipPath -DestinationPath $extractPath -Force
Write-Host "Downloaded and extracted to $extractPath"
