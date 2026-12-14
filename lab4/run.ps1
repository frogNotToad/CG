$cmake = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
Set-Location $PSScriptRoot

if (-not (Test-Path build-debug/CMakeCache.txt)) {
	& $cmake --preset msvc2026-debug
	if ($LASTEXITCODE -ne 0) { exit 1 }
}

& $cmake --build build-debug --parallel
if ($LASTEXITCODE -ne 0) {
	Write-Host "Сборка не прошла, ошибки выше" -ForegroundColor Red
	exit 1
}

$app = Start-Process .\build-debug\Debug\vulkan-starter-app.exe -WorkingDirectory $PSScriptRoot -RedirectStandardOutput "$PSScriptRoot\out.txt" -RedirectStandardError "$PSScriptRoot\err.txt" -PassThru -Wait

$errors = Get-Content out.txt, err.txt
if ($errors) {
	Write-Host "Сообщения программы и слоёв валидации:" -ForegroundColor Yellow
	$errors
} else {
	Write-Host "Ошибок валидации нет" -ForegroundColor Green
}

if ($app.ExitCode -ne 0) {
	Write-Host ("Программа упала: код завершения 0x{0:X8}" -f $app.ExitCode) -ForegroundColor Red
	exit $app.ExitCode
}
