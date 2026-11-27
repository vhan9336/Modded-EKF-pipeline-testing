param(
    [switch]$Test,
    [ValidateRange(1, 65535)]
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $repositoryRoot
$javaSource = Join-Path $repositoryRoot "src\java\research\ekf"
$classOutput = Join-Path $env:TEMP "research-ekf-java-classes"
$sources = Get-ChildItem -LiteralPath $javaSource -Filter "*.java" -File |
    ForEach-Object { $_.FullName }

if (-not $sources) {
    throw "No Java sources were found under $javaSource."
}

New-Item -ItemType Directory -Force -Path $classOutput | Out-Null
& javac --add-modules jdk.httpserver -d $classOutput @sources
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($Test) {
    & java --add-modules jdk.httpserver -cp $classOutput research.ekf.EKFRegressionTests
} else {
    & java --add-modules jdk.httpserver -cp $classOutput research.ekf.EKFWeb $Port
}
exit $LASTEXITCODE
