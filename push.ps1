# One-time push helper. You run this; the token stays in YOUR hands -- it's read at a hidden prompt,
# used for a single push via a transient auth header (never written to .git/config), then discarded.
# Prereq: create an EMPTY repo on github.com first (no README/license), then run this.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$url = Read-Host "GitHub repo URL (e.g. https://github.com/you/captain.git)"
$sec = Read-Host "Paste your GitHub token (input hidden)" -AsSecureString
$tok = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))

git remote remove origin 2>$null | Out-Null
git remote add origin $url

$auth = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("x-access-token:$tok"))
try {
    git -c http.extraHeader="Authorization: Basic $auth" push -u origin main
    Write-Host ""
    Write-Host "If you see 'main -> main' above, your code is on GitHub." -ForegroundColor Green
    Write-Host "NOW REVOKE THE TOKEN YOU JUST USED (GitHub > Settings > Developer settings > PATs)." -ForegroundColor Yellow
} finally {
    $tok = $null; $auth = $null; [GC]::Collect()
}
