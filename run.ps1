[CmdletBinding()]
param([string[]] $Recordings, [ValidateSet('development','holdout')] [string] $Mode = 'development',
      [ValidateSet('dense','sparse')] [string] $Observations = 'dense', [switch] $Smoke, [switch] $Jar,
      [string] $RecordingDir = $env:PP2_RECORDINGS,
      [string] $Label,  # output folder name under build/, defaults to the mode
      [switch] $Continuous,  # experiment: keep one predictor across map changes
      [string] $Pretrain,    # experiment: train on this recording first (unscored); implies -Continuous
      [string[]] $Holdout,  # fresh recordings for -All's holdout runs
      [switch] $All,        # development + holdout, dense + sparse, then scripts/make_figures.py
      [switch] $Test)       # run the Gradle unit tests (gradlew.bat test)
$ErrorActionPreference = 'Stop'
if (!$RecordingDir) { $RecordingDir = Join-Path $PSScriptRoot 'data/recordings' }
# powershell -File passes "a.jsonl,b.jsonl" as one string; accept both forms.
$Recordings = @($Recordings | Where-Object { $_ } | ForEach-Object { $_ -split ',' })
$project = $PSScriptRoot
$out = Join-Path $project 'build'
$classes = Join-Path $out 'classes'
New-Item -ItemType Directory -Force $classes | Out-Null

function Invoke-Checked([string] $program, [string[]] $arguments) {
    & $program @arguments
    if ($LASTEXITCODE -ne 0) { throw "$program exited $LASTEXITCODE" }
}

function Source([string] $owner, [string] $name, [string] $revision) {
    $path = Join-Path $out $name
    if (!(Test-Path (Join-Path $path '.git'))) {
        Invoke-Checked git @('clone', '--quiet', "https://github.com/$owner/$name.git", $path)
    }
    if ((git -C $path rev-parse HEAD) -ne $revision) {
        Invoke-Checked git @('-C', $path, 'checkout', '--quiet', '--detach', $revision)
    }
    Get-ChildItem (Join-Path $path 'src/main/java') -Recurse -Filter '*.java'
}

function MavenJar([string] $artifact) {
    $path = Join-Path $out ($artifact.Split('/')[-1])
    if (!(Test-Path $path)) {
        $partial = "$path.partial"
        Invoke-WebRequest -Uri "https://repo.maven.apache.org/maven2/$artifact" -OutFile $partial
        Move-Item -LiteralPath $partial -Destination $path -Force
    }
    $path
}

if ($Test) { Invoke-Checked (Join-Path $project 'gradlew.bat') @('test'); return }
if ($All) {
    $Holdout = @($Holdout | Where-Object { $_ } | ForEach-Object { $_ -split ',' })
    if (!$Holdout) { throw 'Pass fresh holdout recordings with -Holdout.' }
    foreach ($mode in 'development', 'holdout') {
        foreach ($observations in 'dense', 'sparse') {
            $modeArgs = if ($mode -eq 'holdout') { @('-Recordings', ($Holdout -join ',')) } else { @() }
            Invoke-Checked 'powershell' (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath,
                '-Mode', $mode, '-Observations', $observations) + $modeArgs)
        }
    }
    Invoke-Checked python @((Join-Path $project 'scripts/make_figures.py'))
    return
}
$jgoap = Source fdefelici jgoap 1e9fec3591216130520766948d16e3c5a8430d0d
$jahmm = Source jhauffa jahmm ddbef896810f3f922bc9706a6b62d724710fd00b
$moa = MavenJar 'nz/ac/waikato/cms/moa/moa/2019.05.0/moa-2019.05.0.jar'
$gson = MavenJar 'com/google/code/gson/gson/2.11.0/gson-2.11.0.jar'
$cp = @($classes, $gson, $moa) -join [IO.Path]::PathSeparator
$sources = @($jgoap) + @($jahmm) + @(Get-ChildItem (Join-Path $project 'src') -Recurse -Filter '*.java')
$argsFile = Join-Path $out 'javac.args'
$sources.FullName | ForEach-Object { '"' + $_.Replace('\', '/') + '"' } | Set-Content -Encoding ASCII $argsFile
$javac = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin/javac.exe' } else { 'javac' }
$java = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin/java.exe' } else { 'java' }
Invoke-Checked $javac @('--release', '21', '-encoding', 'UTF-8', '-cp', $cp, '-d', $classes, "@$argsFile")
if ($Jar) {  # library jar: PP2 + bundled JGOAP (MIT) and Jahmm (BSD-3); MOA and Gson stay separate
    $version = '2.1.0'
    $licenses = Join-Path $classes 'META-INF/licenses'
    New-Item -ItemType Directory -Force $licenses | Out-Null
    Copy-Item (Join-Path $project 'LICENSE') (Join-Path $licenses 'player-predictor.txt')
    Copy-Item (Join-Path $out 'jgoap/LICENSE') (Join-Path $licenses 'jgoap.txt')
    Copy-Item (Join-Path $out 'jahmm/LICENSE') (Join-Path $licenses 'jahmm.txt')
    $jarTool = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin/jar.exe' } else { 'jar' }
    $file = Join-Path $out "player-predictor-$version.jar"
    Remove-Item $file -ErrorAction SilentlyContinue
    Invoke-Checked $jarTool @('--create', '--file', $file, '-C', $classes, '.')
    Write-Output $file
    return
}
if ($Smoke) {
    Invoke-Checked $java @('-cp', $cp, 'playerpredictor2.SpaceSmoke')
    return
}
if (!$Recordings) {
    if ($Mode -eq 'holdout') { throw 'Pass fresh recordings explicitly with -Recordings.' }
    if (!(Test-Path $RecordingDir)) { throw "No recordings in $RecordingDir. Pass -Recordings or -RecordingDir." }
    $Recordings = @(Get-ChildItem $RecordingDir -Filter 'session-20261126-20*.jsonl' | Where-Object {
        $_.Name -like 'session-20261126-203916-*' -or $_.Name -like 'session-20261126-204732-*'
    } | ForEach-Object FullName)
    if ($Recordings.Count -ne 2) { throw 'Expected both existing recordings or pass -Recordings explicitly.' }
}
$Recordings = @($Recordings | ForEach-Object { (Resolve-Path -LiteralPath $_).Path })
$report = Join-Path $out "$(if ($Label) { $Label } else { $Mode })/$Observations"
if ($Mode -eq 'holdout' -and (Test-Path $RecordingDir)) {
    $development = Get-ChildItem $RecordingDir -Filter 'session-20261126-20*.jsonl'
    $hashes = @($development | ForEach-Object { (Get-FileHash -LiteralPath $_.FullName).Hash })
    foreach ($recording in $Recordings) {
        if ((Get-FileHash -LiteralPath $recording).Hash -in $hashes) { throw "Development recording in holdout: $recording" }
    }
}
New-Item -ItemType Directory -Force $report | Out-Null
$experiment = @()
if ($Continuous) { $experiment += '-Dpp2.continuous=true' }
if ($Pretrain) { $experiment += "-Dpp2.pretrain=$((Resolve-Path -LiteralPath $Pretrain).Path)" }
Invoke-Checked $java (@('-Xmx1536m') + $experiment + @('-cp', $cp, 'playerpredictor2.Benchmark2', $report,
    (Join-Path $PSScriptRoot 'dashboard.html'), $Mode, $Observations) + $Recordings)
Write-Output (Join-Path $report 'dashboard.html')
