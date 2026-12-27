# Run from normal PowerShell with uv and Python 3.12 available.
$ErrorActionPreference = "Continue"
Set-Location -LiteralPath $PSScriptRoot
uv sync --python 3.12
if ($LASTEXITCODE -ne 0) {
    Write-Error "uv sync failed; no test results were generated."
    exit 1
}

$log = Join-Path $PSScriptRoot "KiemTra.txt"
$checks = @(
    @{ Label = "ruff check ."; Args = @("ruff", "check", ".") },
    @{ Label = "mypy --strict src"; Args = @("mypy", "--strict", "src") },
    @{ Label = "pytest"; Args = @("pytest") }
)
Set-Content -LiteralPath $log -Value "Python 3.12 - Moc 1" -Encoding UTF8
$failed = $false
foreach ($check in $checks) {
    $cmdArgs = $check.Args
    $heading = "`n> " + $check.Label
    Write-Host $heading
    Add-Content -LiteralPath $log -Value $heading -Encoding UTF8
    & uv run --no-sync @cmdArgs 2>&1 |
        ForEach-Object {
            $line = $_.ToString()
            Write-Host $line
            Add-Content -LiteralPath $log -Value $line -Encoding UTF8
        }
    $code = $LASTEXITCODE
    Add-Content -LiteralPath $log -Value ("Exit code: " + $code) -Encoding UTF8
    if ($code -ne 0) { $failed = $true }
}
Write-Host "Saved $log"
if ($failed) { exit 1 }
exit 0
