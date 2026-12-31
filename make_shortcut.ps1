# Makes the "ERLC FSD" icon on the Desktop and in the Start menu.
# Exit code: 0 = Desktop shortcut made, 1 = it was not.
$ErrorActionPreference = 'Stop'

$name   = 'ERLC FSD.lnk'
$root   = $PSScriptRoot
$target = Join-Path $root 'start.bat'
$icon   = Join-Path $root 'assets\fsd.ico'

function New-FsdShortcut([string]$folder) {
    if ([string]::IsNullOrEmpty($folder)) { throw 'Windows did not report the folder location' }
    if (-not (Test-Path -LiteralPath $folder)) {
        [void][System.IO.Directory]::CreateDirectory($folder)
    }
    $path = Join-Path $folder $name
    $link = $shell.CreateShortcut($path)
    $link.TargetPath       = $target
    $link.WorkingDirectory = $root
    if (Test-Path -LiteralPath $icon) { $link.IconLocation = "$icon,0" }
    $link.WindowStyle      = 7
    $link.Description      = 'Start ERLC FSD'
    $link.Save()
    if (-not (Test-Path -LiteralPath $path)) { throw 'the shortcut file did not appear' }
}

try {
    if (-not (Test-Path -LiteralPath $target)) { throw "start.bat not found in $root" }
    $shell = New-Object -ComObject WScript.Shell
    New-FsdShortcut ([Environment]::GetFolderPath('Desktop'))
} catch {
    Write-Host "Could not make the Desktop shortcut: $($_.Exception.Message)"
    exit 1
}

# The Start menu entry is a bonus: failing here does not change the exit code.
try {
    New-FsdShortcut ([Environment]::GetFolderPath('Programs'))
    Write-Host 'ERLC FSD shortcut added to the Desktop and Start menu.'
} catch {
    Write-Host "ERLC FSD Desktop shortcut made, but not the Start menu one: $($_.Exception.Message)"
}
exit 0
