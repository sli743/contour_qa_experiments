# Mirror an external dataset folder from the cluster (/scratch/shaohan/external/<name>)
# to D:\aiqa\external\<name>, with ONE ssh connection (one password prompt).
#
# The local file list (relative path + size) is sent to the server; the server tars only the
# files that are missing locally or differ in size and streams that tar straight into the
# local Windows tar.exe. No archive is written on either side. Re-running resumes: files that
# arrived complete are skipped, a file cut off mid-transfer has the wrong size and is re-sent.
#
#   pwsh -File scripts\download_external_dataset.ps1 nsclc
#   pwsh -File scripts\download_external_dataset.ps1 nsclc -ExcludeDir dicom,totalseg_raw   # skip the bulky folders
#   pwsh -File scripts\download_external_dataset.ps1 nsclc -DryRun                          # only count what would come
#
# To drop the password prompt altogether, set up an ssh key once (ssh-keygen, then append
# ~/.ssh/id_ed25519.pub to ~/.ssh/authorized_keys on the cluster).
param(
    [Parameter(Mandatory = $true)][string]$Dataset,
    [string[]]$ExcludeDir = @(),
    [switch]$DryRun,
    [string]$RemoteHost = "shaohan@login3.chpc.wustl.edu",
    [string]$RemoteBase = "/scratch/shaohan/external",
    [string]$LocalBase = "D:\aiqa\external"
)
$ErrorActionPreference = "Stop"

$remoteRoot = "$RemoteBase/$Dataset"
$localRoot = Join-Path $LocalBase $Dataset
New-Item -ItemType Directory -Force $localRoot | Out-Null
$localFull = (Resolve-Path $localRoot).Path.TrimEnd('\')

# Local inventory: "<size>\t./<relative/path>" (same form as the server's find output).
$sb = [System.Text.StringBuilder]::new()
$nLocal = 0
Get-ChildItem -LiteralPath $localFull -Recurse -File -Force | ForEach-Object {
    $rel = "./" + $_.FullName.Substring($localFull.Length + 1).Replace('\', '/')
    [void]$sb.Append("$($_.Length)`t$rel`n")
    $nLocal++
}
Write-Host "Local: $nLocal files already in $localFull"

# Server side: read the local list from stdin, list remote files (minus excluded top-level
# folders), keep those missing or of a different size, report the count and size on stderr,
# then tar them to stdout (unless dry run).
$remoteScript = @'
set -euo pipefail
root="$1"; dry="$2"; shift 2
cd "$root"
t=$(mktemp); trap 'rm -f "$t" "$t.need"' EXIT
cat > "$t"
prune=()
for d in "$@"; do prune+=( -path "./$d" -prune -o ); done
find . "${prune[@]}" -type f -printf '%s\t%p\n' |
  awk -F'\t' 'NR==FNR { have[$2] = $1; next }
              !(($2 in have) && have[$2] == $1) { print $2; n++; b += $1 }
              END { printf "Server: %d files to send, %.2f GB\n", n, b / 1e9 > "/dev/stderr" }' "$t" - > "$t.need"
[ "$dry" = "1" ] && exit 0
[ -s "$t.need" ] || exit 0
tar -cf - -T "$t.need"
'@
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($remoteScript.Replace("`r`n", "`n")))
$dry = if ($DryRun) { "1" } else { "0" }
$remoteArgs = (@("'$remoteRoot'", $dry) + ($ExcludeDir | ForEach-Object { "'$_'" })) -join " "
$remoteCmd = "bash -c `"`$(echo $b64 | base64 -d)`" fetch $remoteArgs"

# ssh -> tar.exe as a raw byte pipe (.NET processes, so no PowerShell text conversion).
# ssh keeps the console for the password prompt and its own messages.
$ssh = [System.Diagnostics.ProcessStartInfo]::new("ssh")
foreach ($a in @("-o", "ServerAliveInterval=60", $RemoteHost, $remoteCmd)) { $ssh.ArgumentList.Add($a) }
$ssh.UseShellExecute = $false
$ssh.RedirectStandardInput = $true
$ssh.RedirectStandardOutput = $true
$pSsh = [System.Diagnostics.Process]::Start($ssh)

$tarExe = Join-Path $env:SystemRoot "System32\tar.exe"   # bsdtar; Git's tar mangles D:\ paths
$pTar = $null
if (-not $DryRun) {
    $tar = [System.Diagnostics.ProcessStartInfo]::new($tarExe)
    foreach ($a in @("-xvf", "-", "-C", $localFull)) { $tar.ArgumentList.Add($a) }
    $tar.UseShellExecute = $false
    $tar.RedirectStandardInput = $true
    $pTar = [System.Diagnostics.Process]::Start($tar)
}

# The server reads the whole list before it sends anything, so write it first.
$listBytes = [Text.UTF8Encoding]::new($false).GetBytes($sb.ToString())
$pSsh.StandardInput.BaseStream.Write($listBytes, 0, $listBytes.Length)
$pSsh.StandardInput.Close()

$sent = 0L
if ($pTar) {
    $buf = [byte[]]::new(1MB)
    $src = $pSsh.StandardOutput.BaseStream
    $dst = $pTar.StandardInput.BaseStream
    while (($n = $src.Read($buf, 0, $buf.Length)) -gt 0) { $dst.Write($buf, 0, $n); $sent += $n }
    $pTar.StandardInput.Close()
    $pTar.WaitForExit()
} else {
    $pSsh.StandardOutput.BaseStream.CopyTo([System.IO.Stream]::Null)
}
$pSsh.WaitForExit()
if ($pSsh.ExitCode -ne 0) { throw "ssh / remote side failed (exit $($pSsh.ExitCode)); re-run to resume" }
if ($pTar -and $sent -gt 0 -and $pTar.ExitCode -ne 0) { throw "local tar failed (exit $($pTar.ExitCode)); re-run to resume" }
Write-Host ($(if ($DryRun) { "Dry run done." } else { "Done: $localFull" }))
