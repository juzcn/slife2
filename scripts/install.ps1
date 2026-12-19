# slife2 installer for Windows (Windows PowerShell 5.1).
#
#   powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/juzcn/slife2/main/scripts/install.ps1 | iex"
#   .\scripts\install.ps1                 # from a source checkout
#   .\scripts\install.ps1 --dry-run
#   .\scripts\install.ps1 uninstall
#
# Everything installs under the current user: %LOCALAPPDATA%\slife2 for
# binaries, ~\.slife2 for data and configuration.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$script:Mode = 'tool'
$script:Root = $null
$script:SourceDir = $null
$script:Helper = $null
$script:WorkDir = $null
$script:Py = $null
$script:HomeDir = $null
$script:State = $null
$script:Action = 'install'
$script:DryRun = $false
$script:Failed = $false
$script:ProgramHints = @()
# **The parent shell's PATH cannot be changed from here.**  A terminal that
# started before the install keeps the PATH it was given, so the last lines
# have to say so — but only when that is the case.
$script:PathReady = ($env:Path.Split(';') -contains (Join-Path $env:USERPROFILE '.local\bin'))

function Say([string]$Message) { Write-Host $Message }
function Step([string]$Number, [string]$Message) { Write-Host ""; Write-Host "[$Number] $Message" }
function Fail([string]$Message) { Write-Host "error: $Message" -ForegroundColor Red; $script:Failed = $true }
function Die([string]$Message) { throw [System.Exception]::new($Message) }

function Start-DotSpinner {
    # **A step that runs for a minute must look alive.**  The command's output
    # is going to a log file (Invoke-Quiet), so without something moving the
    # terminal shows one line and no sign of work — which is what a hung
    # install looks like.  install.sh's `stage` prints a dot a second for the
    # same reason; a runspace is the thread that can do it while the calling
    # thread waits on the command.
    $stop = New-Object System.Threading.ManualResetEvent($false)
    $runspace = [runspacefactory]::CreateRunspace()
    $runspace.Open()
    $powershell = [powershell]::Create()
    $powershell.Runspace = $runspace
    [void]$powershell.AddScript({
        param($stop)
        while (-not $stop.WaitOne(1000)) { [Console]::Out.Write('.') }
    }).AddArgument($stop)
    return [pscustomobject]@{
        Stop = $stop
        PowerShell = $powershell
        Handle = $powershell.BeginInvoke()
        Runspace = $runspace
    }
}

function Stop-DotSpinner($Spinner) {
    [void]$Spinner.Stop.Set()
    try { [void]$Spinner.PowerShell.EndInvoke($Spinner.Handle) } catch { }
    $Spinner.PowerShell.Dispose()
    $Spinner.Runspace.Dispose()
}

function Invoke-Quiet([scriptblock]$Body, [string]$Message, [switch]$Silent) {
    $log = Join-Path $env:TEMP ("slife2-" + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.log')
    # **Native stderr is output, not a failure.**  With the caller's
    # `$ErrorActionPreference = 'Stop'`, Windows PowerShell 5.1 turns a native
    # command's stderr into an error record once `*>` redirects it, and stops
    # the function: uv's "experimental option" warning failed the Python
    # install.  The exit code is the only verdict this function is entitled to.
    #
    # **A message makes the step a stage, exactly as in install.sh.**  The
    # line is printed without a newline, a dot lands every second while the
    # command runs, and the newline closes it — dots only when stdout is a
    # terminal, so a captured run stays one line per step.  Without `-Message`
    # the call is a probe: silent, with the failure tail suppressed by
    # `-Silent`.
    if ($Message) { Write-Host "  $Message" -NoNewline }
    $spinner = $null
    if ($Message -and -not [Console]::IsOutputRedirected) {
        # Cosmetic; a runspace that cannot start must not fail the install.
        try { $spinner = Start-DotSpinner } catch { $spinner = $null }
    }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        try {
            & $Body *> $log
            $code = $LASTEXITCODE
        }
        finally {
            if ($spinner) { Stop-DotSpinner $spinner }
            if ($Message) { Write-Host '' }
        }
        if ($code -ne 0) {
            if (-not $Silent) {
                Get-Content $log -Tail 20 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
            }
            return $false
        }
        return $true
    }
    catch {
        if (-not $Silent) {
            Get-Content $log -Tail 20 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
        }
        return $false
    }
    finally {
        $ErrorActionPreference = $previous
        Remove-Item $log -Force -ErrorAction SilentlyContinue
    }
}

function Get-UvTools {
    # **`2>$null` alone does not silence native stderr.**  With the caller's
    # `$ErrorActionPreference = 'Stop'`, Windows PowerShell 5.1 turns each
    # redirected stderr line into an error record; `uv tool list` exits 0 but
    # warns about a malformed tool, and that warning aborted the install
    # before it started.  Continue turns the warning back into output that the
    # redirection can drop.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { return @(& uv tool list 2>$null) }
    finally { $ErrorActionPreference = $previous }
}

function Test-Python3 {
    # **The Store's alias is not an interpreter.**  Every Windows 11 install
    # ships `%LOCALAPPDATA%\Microsoft\WindowsApps\python3.exe` — a stub that is
    # on PATH and exits 9009 with "Python was not found".  `Get-Command
    # python3` therefore answers yes for a name that cannot run a script, and
    # the miss only surfaced at the first real run (the `baidu-search` skill's
    # `python3 scripts/search.py`, or this installer's own verification).
    # Running the command is the only check that tells the stub from Python.
    # The application, not any profile function of the same name: a function
    # sets no `$LASTEXITCODE`, and the check would read a stale one.
    $command = Get-Command python3 -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $command) { return $false }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $command.Source --version *> $null
        return ($LASTEXITCODE -eq 0)
    }
    catch { return $false }
    finally { $ErrorActionPreference = $previous }
}

function Parse-Arguments {
    foreach ($arg in $args) {
        $lower = $arg.ToLowerInvariant()
        if ($lower -eq 'install' -or $lower -eq 'uninstall') { $script:Action = $lower }
        elseif ($lower -eq '--dry-run' -or $lower -eq '-dryrun') { $script:DryRun = $true }
        elseif ($lower -eq '--help' -or $lower -eq '-help' -or $lower -eq '-h') {
            Say 'usage: install.ps1 [install|uninstall] [--dry-run]'
            $script:Action = 'help'
            return
        }
        elseif ($lower.StartsWith('-')) { Die "unknown option: $arg" }
        else { Die "unknown action: $arg" }
    }
    if ($script:DryRun -and $script:Action -ne 'install') { Die '--dry-run applies to install' }
}

function Test-Checkout([string]$Path) {
    if (-not $Path) { return $false }
    $pyproject = Join-Path $Path 'pyproject.toml'
    if (-not (Test-Path $pyproject)) { return $false }
    return [bool](Select-String -Path $pyproject -Pattern 'name = "slife2"' -Quiet)
}

function Resolve-Mode {
    $candidates = @()
    if ($PSScriptRoot) { $candidates += (Split-Path -Parent $PSScriptRoot) }
    if ($PWD) { $candidates += $PWD.Path }
    foreach ($candidate in $candidates) {
        if (Test-Checkout $candidate) {
            $script:Mode = 'checkout'
            $script:Root = (Resolve-Path $candidate).Path
            $script:SourceDir = $script:Root
            $script:Helper = Join-Path $script:Root 'scripts\install_helper.py'
            [void](Set-Location $script:Root)
            return
        }
    }
    $script:Mode = 'tool'
}

function Resolve-DataHome {
    if ($script:Mode -eq 'checkout') {
        if ($env:SLIFE2_DATA_DIR) {
            $script:HomeDir = $env:SLIFE2_DATA_DIR
            if (-not [IO.Path]::IsPathRooted($script:HomeDir)) {
                $script:HomeDir = Join-Path $script:Root $script:HomeDir
            }
        }
        else { $script:HomeDir = $script:Root }
    }
    elseif ($env:SLIFE2_DATA_DIR) {
        $script:HomeDir = $env:SLIFE2_DATA_DIR
        if (-not [IO.Path]::IsPathRooted($script:HomeDir)) {
            $script:HomeDir = Join-Path (Get-Location).Path $script:HomeDir
        }
    }
    else { $script:HomeDir = Join-Path $env:USERPROFILE '.slife2' }
    if ($env:SLIFE2_INSTALL_STATE) { $script:State = $env:SLIFE2_INSTALL_STATE }
    else { $script:State = Join-Path $script:HomeDir '.install-state.tsv' }
}

function Get-PathWithDirectoryFirst([string]$Path, [string]$Directory) {
    # **A directory this installer owns goes first.**  Windows resolves a name
    # by the first PATH entry that holds it, and
    # `%LOCALAPPDATA%\Microsoft\WindowsApps` — where the Store's `python3.exe`
    # alias lives (see Test-Python3) — sits near the front of a default user
    # PATH.  An entry that is only added when absent stays behind that alias,
    # which is how `python3` kept resolving to the stub on every new shell.
    if (-not $Path) { return $Directory }
    $entries = @($Path.Split(';') | Where-Object { $_ -and $_ -ne $Directory })
    return ((@($Directory) + $entries) -join ';')
}

function Add-UserPath([string]$Directory) {
    if (-not $Directory) { return }
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $userPath) { $userPath = '' }
    $entries = @($userPath.Split(';') | Where-Object { $_ })
    if ($entries.Count -eq 0 -or $entries[0] -ne $Directory) {
        [Environment]::SetEnvironmentVariable(
            'Path', (Get-PathWithDirectoryFirst $userPath $Directory), 'User')
    }
    $env:Path = Get-PathWithDirectoryFirst $env:Path $Directory
}

function Update-ProcessPath {
    $parts = @()
    foreach ($scope in @('Machine', 'User')) {
        $value = [Environment]::GetEnvironmentVariable('Path', $scope)
        if ($value) { $parts += $value.Split(';') }
    }
    foreach ($part in $env:Path.Split(';')) {
        if ($part -and ($parts -notcontains $part)) { $parts += $part }
    }
    $local = Join-Path $env:USERPROFILE '.local\bin'
    if (Test-Path $local) { $parts = @($local) + $parts }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        $bin = & uv tool dir --bin 2>$null
        if ($bin) { $parts = @($bin) + $parts }
    }
    $env:Path = (($parts | Where-Object { $_ } | Select-Object -Unique) -join ';')
}

function Get-RemoteFile([string]$Url, [string]$Path) {
    # curl.exe draws a progress bar and is much faster than PS 5.1's
    # Invoke-WebRequest on a large response; fall back to IWR (which also
    # draws progress) when curl.exe is absent.
    #
    # **A connection that opens and then goes quiet is not a slow download.**
    # curl waits on the kernel's retransmits for minutes; the speed limit turns
    # the silence into a timeout --retry handles, and the connect timeout
    # covers a handshake that is never answered.
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fL --progress-bar --retry 5 --retry-delay 1 --retry-connrefused `
            --connect-timeout 15 --speed-limit 10240 --speed-time 30 -o $Path $Url
        if ($LASTEXITCODE -eq 0) { return $true }
    }
    # **Windows PowerShell 5.1's Invoke-WebRequest has no
    # -MaximumRetryCount** (that is PowerShell 7's), so the retry is a loop.
    # -TimeoutSec matters: a response that stops arriving must become a
    # failure, not a wait.
    foreach ($attempt in 1..5) {
        try {
            Invoke-WebRequest -Uri $Url -OutFile $Path -UseBasicParsing -ErrorAction Stop -TimeoutSec 100
            return $true
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }
    return $false
}

function Get-RemoteText([string]$Url) {
    # The same retry, for a response read into memory rather than written out.
    foreach ($attempt in 1..5) {
        try {
            return (Invoke-WebRequest -Uri $Url -UseBasicParsing -ErrorAction Stop -TimeoutSec 60).Content
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }
    return $null
}

function Test-BrokerListening {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $pending = $client.BeginConnect('127.0.0.1', 1883, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne(300)) { $client.Close(); return $false }
        $client.EndConnect($pending)
        $client.Close()
        return $true
    }
    catch { return $false }
}

function Add-Owned([string]$Manager, [string]$Package, [string]$Tool) {
    $directory = Split-Path -Parent $script:State
    if (-not (Test-Path $directory)) { [void](New-Item -ItemType Directory -Path $directory -Force) }
    if (-not (Test-Path $script:State)) {
        [IO.File]::WriteAllText($script:State, "# host=$env:COMPUTERNAME`n", $Utf8NoBom)
    }
    $line = "$Manager`t$Package`t$Tool"
    foreach ($existing in Get-Content $script:State -Encoding UTF8) {
        if ($existing -eq $line) { return }
    }
    [IO.File]::AppendAllText($script:State, "$line`n", $Utf8NoBom)
}

function Ensure-Uv {
    Update-ProcessPath
    # **An installed uv is the requirement; updating it is the operator's
    # call.**  `uv self update` runs astral's installer, whose download has no
    # connect timeout: where the release host stalls, this first step sits
    # silent for minutes before the install has begun.  Installing is not
    # upgrading, the same rule the Python patch version follows below.
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        return
    }
    Say '  installing uv'
    $installer = Get-RemoteText 'https://astral.sh/uv/install.ps1'
    if (-not $installer) { Die 'uv could not be installed' }
    try {
        Invoke-Expression $installer
    }
    catch { Die "uv could not be installed: $($_.Exception.Message)" }
    Add-UserPath (Join-Path $env:USERPROFILE '.local\bin')
    Update-ProcessPath
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Die 'uv is not on PATH' }
    Add-Owned 'local' (Join-Path $env:USERPROFILE '.local\bin\uv.exe') 'uv'
}

function Ensure-Python {
    # **Installing is not upgrading.**  `--upgrade` fetched the latest 3.13
    # patch on every run, and uv keeps the patch it replaced because a virtual
    # environment may still point into it: repeated runs leave a ~100 MB
    # interpreter behind each time.  A 3.13 that is already there is the
    # requirement; moving to a newer patch is the operator's call
    # (`uv python upgrade 3.13`).
    $installed = Invoke-Quiet { & uv python find 3.13 --no-python-downloads } -Silent
    if ($installed -and (Test-Python3)) {
        Say '  Python 3.13 is already installed'
        Update-ProcessPath
        return
    }
    # **`--default` was behind `--preview` in uv 0.7.**  An older uv still
    # installs 3.13 with the preview flag, so retry rather than failing the run
    # on a flag it does not know.
    if (-not (Invoke-Quiet { & uv python install 3.13 --default } -Message 'installing Python 3.13' -Silent)) {
        if (-not (Invoke-Quiet { & uv python install 3.13 --preview --default } -Message 'installing Python 3.13')) {
            Die 'Python 3.13 could not be installed'
        }
    }
    # **The launchers must outrank the Store alias.**  `--default` writes
    # `python.exe`, `python3.exe` and `python3.13.exe` into `~\.local\bin`.
    # The alias in WindowsApps carries two of those names and comes first in a
    # default user PATH, so the directory has to lead the PATH for `python3`
    # to mean this interpreter in a shell the installer did not start.
    Add-UserPath (Join-Path $env:USERPROFILE '.local\bin')
    Update-ProcessPath
}

function Download-Source {
    $script:WorkDir = Join-Path $env:TEMP ("slife2-source-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    [void](New-Item -ItemType Directory -Path $script:WorkDir -Force)
    $zip = Join-Path $script:WorkDir 'source.zip'
    Say '  downloading slife2'
    if (-not (Get-RemoteFile 'https://github.com/juzcn/slife2/archive/refs/heads/main.zip' $zip)) {
        if (-not (Get-RemoteFile 'https://gitee.com/juzcn/slife2/repository/archive/main.zip' $zip)) {
            Die 'slife2 could not be downloaded'
        }
    }
    Say '  extracting slife2'
    # **Silent, and without the Archive module.**  `Expand-Archive` loads a
    # module and redraws the console while it works; the .NET call is the same
    # extraction with none of that, and matches the shell installer's quiet
    # `tar`.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, $script:WorkDir)
    $source = Get-ChildItem $script:WorkDir -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName 'pyproject.toml') } |
        Select-Object -First 1
    if (-not $source) { Die 'the downloaded source is incomplete' }
    $script:SourceDir = $source.FullName
    $script:Helper = Join-Path $script:SourceDir 'scripts\install_helper.py'
    if (-not (Test-Path $script:Helper)) { Die 'the downloaded source is incomplete' }
}

function Install-SlifeTool {
    $wasInstalled = [bool]((Get-UvTools) -match '^slife2\s')
    if (-not (Invoke-Quiet { & uv tool install --python 3.13 --force $script:SourceDir } -Message 'installing slife2')) {
        Die 'slife2 could not be installed'
    }
    if (-not $wasInstalled) { Add-Owned 'uv-tool' 'slife2' 'slife2' }
    [void](Invoke-Quiet { & uv tool update-shell })
    Update-ProcessPath
    $toolDir = (& uv tool dir 2>$null | Select-Object -First 1)
    $script:Py = Join-Path $toolDir 'slife2\Scripts\python.exe'
    if (-not (Test-Path $script:Py)) { Die 'the slife2 environment is incomplete' }
}

function Ensure-Credstore {
    if (Get-Command credstore -ErrorAction SilentlyContinue) { return }
    if (-not (Invoke-Quiet { & uv tool install --python 3.13 credstore } -Message 'installing credstore')) {
        Die 'credstore could not be installed'
    }
    Update-ProcessPath
    Add-Owned 'uv-tool' 'credstore' 'credstore'
}

function Ensure-Venv {
    $script:Py = Join-Path $script:Root '.venv\Scripts\python.exe'
    if (-not (Test-Path $script:Py)) {
        if (-not (Invoke-Quiet { & uv venv --python 3.13 } -Message 'creating the virtualenv')) {
            Die 'the virtualenv could not be created'
        }
    }
    & $script:Py -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)'
    if ($LASTEXITCODE -ne 0) { Die 'the existing .venv uses another Python; rebuild it with: uv venv --python 3.13' }
    & $script:Py -c "import sqlite3; c = sqlite3.connect(':memory:'); c.enable_load_extension(True)"
    if ($LASTEXITCODE -ne 0) { Die 'the existing .venv cannot load SQLite extensions' }
}

function Sync-Checkout {
    if (-not (Invoke-Quiet { & uv sync --upgrade --inexact } -Message 'syncing dependencies')) {
        Die 'uv sync failed'
    }
}

function Seed-Config {
    if ($script:Mode -eq 'checkout') {
        & $script:Py $script:Helper seed --source (Join-Path $script:SourceDir 'slife2.yaml') --home $script:HomeDir | Out-Null
    }
    else {
        # **The helper's lines are the install's report, not a return value.**
        # `Invoke-Install` is called as `$code = Invoke-Install`, and an
        # assignment captures everything a function writes to the success
        # stream — a native process's stdout included.  `Say` writes to the
        # host, so the person sees where the configuration went (and, on an
        # upgrade, that the old file was kept as slife2-deprecated.yaml).
        & $script:Py $script:Helper seed --source (Join-Path $script:SourceDir 'slife2.yaml') --home $script:HomeDir |
            ForEach-Object { Say $_ }
    }
    if ($LASTEXITCODE -ne 0) { Die 'the configuration could not be prepared' }
}

function Get-Requirements {
    # The shipped configuration, never the home's: this script installs what the
    # release it is placing needs, and the home's file may still be the last
    # release's (or one the new build refuses).  A checkout's source is its home.
    $lines = & $script:Py $script:Helper require --source $script:SourceDir --home $script:HomeDir
    if ($LASTEXITCODE -ne 0) { Die 'the shipped configuration could not be read' }
    $requirements = @()
    foreach ($line in $lines) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line.Split("`t")
        if ($parts.Count -ge 2) {
            # The third field is a `cli:` entry's install line, present only
            # when that entry is the program's sole claimant.  It is printed
            # when the program is missing, not executed.
            $hint = ''
            if ($parts.Count -ge 3) { $hint = ($parts[2..($parts.Count - 1)] -join "`t") }
            $requirements += [pscustomobject]@{
                Executable = $parts[0]
                Provenance = $parts[1]
                InstallHint = $hint
            }
        }
    }
    return $requirements
}

function Test-NodeVersion {
    $version = (& node --version) -replace '^v', ''
    $major = 0
    if (-not [int]::TryParse($version.Split('.')[0], [ref]$major)) { return $false }
    return ($major -ge 24)
}

function Get-NodeLts {
    $arch = switch ($env:PROCESSOR_ARCHITECTURE) {
        'ARM64' { 'arm64' }
        'x86' { 'x86' }
        default { 'x64' }
    }
    $sums = Get-RemoteText 'https://nodejs.org/dist/latest-v24.x/SHASUMS256.txt'
    if (-not $sums) {
        if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) { return $null }
        $sums = (& curl.exe -fsSL --retry 5 --retry-delay 1 --retry-connrefused `
            --connect-timeout 15 --max-time 60 'https://nodejs.org/dist/latest-v24.x/SHASUMS256.txt') -join "`n"
    }
    $line = ($sums -split "`n") | Where-Object { $_ -match "node-v[0-9.]+-win-$arch\.zip" } | Select-Object -First 1
    if (-not $line) { return $null }
    $parts = $line.Trim() -split '\s+'
    return [pscustomobject]@{
        Version = ($parts[1] -replace '^node-', '' -replace "-win-$arch\.zip$", '')
        File = $parts[1]
        Sha = $parts[0]
    }
}

function Install-Node {
    $info = Get-NodeLts
    if (-not $info) { return $false }
    $tools = Join-Path $env:LOCALAPPDATA 'slife2\tools'
    $nodeDir = Join-Path $tools 'node'
    $zip = Join-Path $env:TEMP ("node-" + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.zip')
    $expand = Join-Path $env:TEMP ("node-expand-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    Say "  downloading node $($info.Version)"
    if (-not (Get-RemoteFile "https://nodejs.org/dist/latest-v24.x/$($info.File)" $zip)) { return $false }
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $info.Sha.ToUpperInvariant()) {
        Remove-Item -Force $zip -ErrorAction SilentlyContinue
        return $false
    }
    Say '  extracting node'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, $expand)
    $inner = Get-ChildItem $expand -Directory | Select-Object -First 1
    if (-not $inner) { return $false }
    if (Test-Path $nodeDir) { Remove-Item -Recurse -Force $nodeDir }
    [void](New-Item -ItemType Directory -Path $nodeDir -Force)
    Move-Item (Join-Path $inner.FullName '*') $nodeDir -Force
    Remove-Item -Recurse -Force $expand -ErrorAction SilentlyContinue
    Remove-Item -Force $zip -ErrorAction SilentlyContinue
    Add-UserPath $nodeDir
    Update-ProcessPath
    return [bool](Get-Command npx -ErrorAction SilentlyContinue)
}

function Ensure-Node {
    $nodeDir = Join-Path $env:LOCALAPPDATA 'slife2\tools\node'
    # **Too old is the same gap as missing.**  The requirement is Node 24; a
    # copy that cannot answer it falls through to the user-level install,
    # whose directory leads the user PATH.
    if ((Get-Command node -ErrorAction SilentlyContinue) -and (Get-Command npx -ErrorAction SilentlyContinue)) {
        if (Test-NodeVersion) {
            if (Test-Path $nodeDir) {
                $info = Get-NodeLts
                if ($info -and ((& node --version) -replace '^v', '') -ne $info.Version) {
                    if (Install-Node) { Say "  upgraded node $($info.Version)" }
                }
            }
            return
        }
    }
    $info = Get-NodeLts
    if ($info -and (Install-Node)) {
        Add-Owned 'local' $nodeDir 'node'
        Say "  installed node $($info.Version)"
    }
    else { Fail 'Node.js could not be installed' }
}

function Ensure-Cloudflared {
    $target = Join-Path $env:LOCALAPPDATA 'slife2\tools\cloudflared.exe'
    $installed = Test-Path $target
    if (-not $installed -and (Get-Command cloudflared -ErrorAction SilentlyContinue)) { return }
    # curl writes the file, not the directory: on a machine that has never had
    # a `~/.local` install, `%LOCALAPPDATA%\slife2\tools` does not exist yet.
    [void](New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force)
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'x86') { '386' } else { 'amd64' }
    $url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-$arch.exe"
    Say '  downloading cloudflared'
    # **Download beside the destination and rename it into place.**  A
    # transfer that stops halfway would leave a truncated executable behind
    # the name, and writing over a running `cloudflared` fails; a rename
    # replaces the name, not the running image.
    $staged = Join-Path (Split-Path -Parent $target) ('.cloudflared.' + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.exe')
    $placed = [bool](Get-RemoteFile $url $staged)
    if ($placed) {
        try { Move-Item -Force $staged $target -ErrorAction Stop }
        catch { $placed = $false }
    }
    Remove-Item -Force $staged -ErrorAction SilentlyContinue
    if (-not $placed) {
        # **A working copy is the requirement met.**  A refresh can fail on
        # its own — GitHub's release CDN answers 504 — and the install must
        # not report a dependency missing while the old binary still runs.
        if ($installed) { Say '  keeping the installed cloudflared'; return }
        Fail 'cloudflared could not be downloaded'
        return
    }
    Add-UserPath (Split-Path -Parent $target)
    Update-ProcessPath
    Add-Owned 'local' $target 'cloudflared'
    Say '  installed cloudflared'
}

function Ensure-CuaDriver {
    if (Get-Command cua-driver -ErrorAction SilentlyContinue) { return }
    # **The vendor's installer is the only thing that knows the release
    # layout** (a versioned directory behind two directory junctions), and it
    # verifies the download itself: SHA256SUMS and the Authenticode signature
    # of every staged executable.  -NoAutoStart and -NoConnect keep it to this
    # installer's contract: no logon task, and no edits to other agents'
    # configs.  -NoTest skips its self-test, which reads the screen and moves
    # the pointer — a side effect an install should not have.
    $installer = Join-Path $env:TEMP ('cua-driver-install-' + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.ps1')
    if (-not (Get-RemoteFile 'https://cua.ai/driver/install.ps1' $installer)) {
        Fail 'cua-driver could not be downloaded'
        return
    }
    $ok = Invoke-Quiet { & powershell -NoProfile -ExecutionPolicy Bypass -File $installer -NoAutoStart -NoConnect -NoTest } -Message 'installing cua-driver'
    Remove-Item -Force $installer -ErrorAction SilentlyContinue
    if (-not $ok) { Fail 'cua-driver could not be installed'; return }
    Update-ProcessPath
    if (-not (Get-Command cua-driver -ErrorAction SilentlyContinue)) {
        Fail 'cua-driver is not on PATH after the install'
        return
    }
    Add-Owned 'local' 'cua-driver' 'cua-driver'
    Say '  installed cua-driver'
}

function Ensure-Mosquitto {
    if (Get-Command mosquitto -ErrorAction SilentlyContinue) { return }
    if (Test-BrokerListening) { return }
    Fail 'mosquitto is unavailable; install it from https://mosquitto.org/download/ or run a broker on 127.0.0.1:1883'
}

function Ensure-UvTool([string]$Executable, [string]$Python) {
    if (Get-Command $Executable -ErrorAction SilentlyContinue) {
        if ((Get-UvTools) -match "^$Executable\s") {
            [void](Invoke-Quiet { & uv tool upgrade $Executable } -Message "upgrading $Executable")
        }
        return
    }
    if (Invoke-Quiet { & uv tool install --python $Python $Executable } -Message "installing $Executable") {
        [void](Invoke-Quiet { & uv tool update-shell })
        Update-ProcessPath
        Add-Owned 'uv-tool' $Executable $Executable
        Say "  installed $Executable"
    }
    else { Fail "$Executable could not be installed" }
}

function Install-Dependencies([object[]]$Requirements) {
    $seen = @{ 'uv' = $true; 'python' = $true }
    foreach ($requirement in $Requirements) {
        $exe = $requirement.Executable
        $tool = switch ($exe) { 'npx' { 'node' } 'node' { 'node' } default { $exe } }
        if ($seen.ContainsKey($tool)) { continue }
        $seen[$tool] = $true
        switch ($tool) {
            'python3' { if (-not (Test-Python3)) { Fail 'python3 does not run' } }
            'uvx' { if (-not (Get-Command uvx -ErrorAction SilentlyContinue)) { Fail 'uvx is missing' } }
            'mosquitto' { Ensure-Mosquitto }
            'cloudflared' { Ensure-Cloudflared }
            'cua-driver' { Ensure-CuaDriver }
            'node' { Ensure-Node }
            'ssh' { if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) { Fail 'ssh is missing; install an OpenSSH client' } }
            'yt-dlp' { Ensure-UvTool 'yt-dlp' '3.13' }
            'browser-harness' { Ensure-UvTool 'browser-harness' '3.12' }
            default {
                # A configured install line is the operator's answer for a
                # program this script cannot provide; verification prints it
                # rather than failing the run.  Without one, it is a gap.
                if (-not (Get-Command $exe -ErrorAction SilentlyContinue) -and -not $requirement.InstallHint) {
                    Fail "$exe is missing and has no user-level installer ($($requirement.Provenance))"
                }
            }
        }
    }
}

function Invoke-Verification([object[]]$Requirements) {
    foreach ($requirement in $Requirements) {
        if (Get-Command $requirement.Executable -ErrorAction SilentlyContinue) { continue }
        if ($requirement.Executable -eq 'mosquitto' -and (Test-BrokerListening)) { continue }
        # The one miss that is the operator's to fix rather than a failed
        # install, exactly as an unset credential is: the config carries the
        # command, and the run reports success with the command printed.
        if ($requirement.InstallHint) {
            $script:ProgramHints += [pscustomobject]@{
                Executable = $requirement.Executable
                InstallHint = $requirement.InstallHint
                Provenance = $requirement.Provenance
            }
            continue
        }
        Fail "$($requirement.Executable) is missing ($($requirement.Provenance))"
    }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        & uv --version | Out-Null; if ($LASTEXITCODE -ne 0) { Fail 'uv does not run' }
    }
    else { Fail 'uv is missing' }
    if (Get-Command uvx -ErrorAction SilentlyContinue) {
        & uvx --version | Out-Null; if ($LASTEXITCODE -ne 0) { Fail 'uvx does not run' }
    }
    else { Fail 'uvx is missing' }
    if (-not (Test-Python3)) { Fail 'python3 does not run' }
    & $script:Py -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)'
    if ($LASTEXITCODE -ne 0) { Fail 'Python 3.13 is not available' }
    & $script:Py -c "import sqlite3, sqlite_vec; c = sqlite3.connect(':memory:'); c.enable_load_extension(True); sqlite_vec.load(c)"
    if ($LASTEXITCODE -ne 0) { Fail 'SQLite extensions are not available' }
    & $script:Py -c 'import slife2'
    if ($LASTEXITCODE -ne 0) { Fail 'slife2 does not import' }
    # The module, not the console script: `slife2 --help` on PATH can be a
    # stale shim or profile alias that runs the TUI instead of answering the
    # flag.  `-m slife2` is this environment's code and argparse handles it.
    & $script:Py -m slife2 --help | Out-Null
    if ($LASTEXITCODE -ne 0) { Fail 'slife2 does not run' }
}

function Show-ProgramHints {
    if ($script:ProgramHints.Count -eq 0) { return }
    Say ''
    Say '  programs: install the ones you have not set up:'
    foreach ($program in $script:ProgramHints) {
        Say ("    {0}    {1}    ({2})" -f $program.Executable, $program.InstallHint, $program.Provenance)
    }
}

function Show-Credentials {
    if (-not $script:Py -or -not $script:Helper) { return }
    $lines = & $script:Py $script:Helper secrets --source $script:SourceDir 2>$null
    if ($LASTEXITCODE -ne 0) { return }
    $needs = @($lines | Where-Object { $_ })
    if ($needs.Count -eq 0) { return }
    Say ''
    Say "  credentials: store the ones you have not set with 'credstore set':"
    foreach ($line in $needs) {
        $parts = $line.TrimEnd("`r") -split "`t", 2
        $key = $parts[0]
        $origins = if ($parts.Count -gt 1) { $parts[1] } else { '' }
        Say ("    credstore set {0}    ({1})" -f $key, $origins)
    }
}

function Show-Next {
    Write-Host ''
    if ($script:Failed) { Say 'Installation failed.'; return }
    $version = (& $script:Py -c 'import slife2; print(slife2.__version__)' 2>$null)
    if ($version) { Say "Installed slife2 $version." }
    else { Say 'Installed slife2.' }
    if ($script:Mode -eq 'checkout') {
        Say '  run:     uv run slife2'
    }
    else {
        Say '  run:     slife2'
        if (-not $script:PathReady) {
            Say '  shell:   open a new terminal   (this one started before the install)'
        }
    }
    Say "  data:    $($script:HomeDir)"
    Say "  config:  $(Join-Path $script:HomeDir 'slife2.yaml')"
    Show-ProgramHints
    Show-Credentials
}

function Invoke-Install {
    Say "slife2 installer ($($script:Mode))"
    Step '1/4' 'uv'
    Ensure-Uv
    Step '2/4' 'Python 3.13'
    Ensure-Python
    Step '3/4' 'slife2'
    if ($script:Mode -eq 'checkout') {
        Ensure-Venv
        Seed-Config
        Sync-Checkout
    }
    else {
        Download-Source
        Install-SlifeTool
        Seed-Config
    }
    Ensure-Credstore
    Step '4/4' 'dependencies'
    $requirements = Get-Requirements
    Install-Dependencies $requirements
    Invoke-Verification $requirements
    Show-Next
    if ($script:Failed) { return 1 }
    return 0
}

function Invoke-DryRun {
    Say "slife2 installer ($($script:Mode), dry run)"
    if ($script:Mode -eq 'checkout') {
        Say '  would validate .venv, sync dependencies, and install configured programs'
    }
    else {
        Say '  would install slife2 as a uv tool and install configured programs'
    }
    return 0
}

function Invoke-Uninstall {
    if (-not (Test-Path $script:State)) { Say 'Nothing to uninstall.'; return 0 }
    $entries = @()
    foreach ($line in Get-Content $script:State -Encoding UTF8) {
        if ($line.StartsWith('#') -or [string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line.Split("`t")
        if ($parts.Count -ge 3) {
            $entries += [pscustomobject]@{ Manager = $parts[0]; Package = $parts[1]; Tool = $parts[2] }
        }
    }
    if ($entries.Count -eq 0) { Say 'Nothing to uninstall.'; return 0 }

    Say 'Uninstalling slife2 components...'
    $keep = @()
    $code = 0
    foreach ($entry in $entries) {
        $ok = $true
        switch ($entry.Manager) {
            'local' {
                switch ($entry.Tool) {
                    'node' { Remove-Item -Recurse -Force (Join-Path $env:LOCALAPPDATA 'slife2\tools\node') -ErrorAction SilentlyContinue }
                    'cloudflared' { Remove-Item -Force (Join-Path $env:LOCALAPPDATA 'slife2\tools\cloudflared.exe') -ErrorAction SilentlyContinue }
                    'cua-driver' {
                        $bin = Join-Path $env:LOCALAPPDATA 'Programs\Cua\cua-driver\bin'
                        $visible = Split-Path -Parent $bin
                        $driverHome = Join-Path $env:USERPROFILE '.cua-driver'
                        Remove-Item -Recurse -Force $visible -ErrorAction SilentlyContinue
                        Remove-Item -Recurse -Force $driverHome -ErrorAction SilentlyContinue
                        if (Test-Path $visible) { $ok = $false }
                        if (Test-Path $driverHome) { $ok = $false }
                        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
                        if ($userPath) {
                            $kept = @($userPath.Split(';') | Where-Object { $_ -and ($_ -ne $bin) })
                            if ($kept.Count -ne $userPath.Split(';').Count) {
                                [Environment]::SetEnvironmentVariable('Path', ($kept -join ';'), 'User')
                            }
                        }
                    }
                    'uv' {
                        Remove-Item -Force (Join-Path $env:USERPROFILE '.local\bin\uv.exe') -ErrorAction SilentlyContinue
                        Remove-Item -Force (Join-Path $env:USERPROFILE '.local\bin\uvx.exe') -ErrorAction SilentlyContinue
                    }
                    default { if ($entry.Package) { Remove-Item -Recurse -Force $entry.Package -ErrorAction SilentlyContinue } }
                }
            }
            'uv-tool' {
                & uv tool uninstall $entry.Package | Out-Null
                if ($LASTEXITCODE -ne 0) { $ok = $false }
            }
            default { $ok = $false }
        }
        if (-not $ok) { $keep += $entry; $code = 1 }
    }

    $text = "# host=$env:COMPUTERNAME`n"
    foreach ($entry in $keep) { $text += "$($entry.Manager)`t$($entry.Package)`t$($entry.Tool)`n" }
    [IO.File]::WriteAllText($script:State, $text, $Utf8NoBom)
    if ($code -eq 0) { Say 'Uninstalled.' }
    else { Say 'Some components could not be removed.' }
    return $code
}

$code = 0
try {
    Parse-Arguments @args
    if ($script:Action -ne 'help') {
        Resolve-Mode
        Resolve-DataHome
        if ($script:Action -eq 'install') {
            if ($script:DryRun) { $code = Invoke-DryRun } else { $code = Invoke-Install }
        }
        else { $code = Invoke-Uninstall }
    }
}
catch {
    Fail $_.Exception.Message
    $code = 2
}
# **An inline run (`irm ... | iex`) lives in the caller's shell.**  `exit` here
# closes the window or pane the command was pasted into — Windows Terminal then
# switches to another window, which looks like something was started.  Return
# to the prompt instead; a script file (`-File`, install.cmd) still reports its
# code.
if ($PSScriptRoot) { exit $code }
