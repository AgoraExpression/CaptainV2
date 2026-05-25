@echo off
:: All aboard -- start a terminal chat with cap. Say "byecap" to leave.
:: Pure CLI: no browser, no server. Clone the repo and run this with any JDK 17+.
setlocal
set "ROOT=%~dp0"
set "JAVA=%ROOT%jdk\jdk-21.0.11+10\bin\java.exe"
if not exist "%JAVA%" set "JAVA=java"
if not exist "%ROOT%bin\com\geomind\hdc\Captain.class" (
  call "%ROOT%build.cmd" || exit /b 1
)
cd /d "%ROOT%"
"%JAVA%" -cp "%ROOT%bin" com.geomind.hdc.Captain %*
endlocal
