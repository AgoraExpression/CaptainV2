@echo off
setlocal
set "ROOT=%~dp0"
:: Use the bundled portable JDK if present; otherwise fall back to a system JDK 17+ on PATH.
set "JAVAC=%ROOT%jdk\jdk-21.0.11+10\bin\javac.exe"
if not exist "%JAVAC%" set "JAVAC=javac"
if not exist "%ROOT%bin" mkdir "%ROOT%bin"
echo Compiling...
dir /s /b "%ROOT%src\*.java" > "%TEMP%\geomind_sources.txt"
"%JAVAC%" -d "%ROOT%bin" @"%TEMP%\geomind_sources.txt"
if errorlevel 1 ( echo BUILD FAILED & exit /b 1 )
del "%TEMP%\geomind_sources.txt"
echo BUILD OK
endlocal
