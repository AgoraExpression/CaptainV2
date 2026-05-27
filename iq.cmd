@echo off
setlocal
set "ROOT=%~dp0"
set "JAVA=%ROOT%jdk\jdk-21.0.11+10\bin\java.exe"
if not exist "%JAVA%" set "JAVA=java"
if not exist "%ROOT%bin\com\geomind\hdc\IntelligenceBattery.class" (
  call "%ROOT%build.cmd" || exit /b 1
)
"%JAVA%" -Xmx2g -cp "%ROOT%bin" com.geomind.hdc.IntelligenceBattery %*
endlocal
