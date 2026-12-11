# Copy what the Docker image needs into a folder that can be pushed to a Hugging Face Space.
param([Parameter(Mandatory = $true)][string]$Out)
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($p in @("ganitguru", "configs", "data\exam_demo")) {
    robocopy (Join-Path $root $p) (Join-Path $Out $p) /E /XD __pycache__ /NFL /NDL /NJH /NJS | Out-Null
}
foreach ($f in @("Dockerfile", ".dockerignore", "requirements.txt", "data\ncert_eval.jsonl", "data\test_frozen.jsonl")) {
    $dst = Join-Path $Out $f
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    Copy-Item (Join-Path $root $f) $dst -Force
}
Copy-Item (Join-Path $PSScriptRoot "README.md") (Join-Path $Out "README.md") -Force
Write-Output "Space folder ready: $Out"
