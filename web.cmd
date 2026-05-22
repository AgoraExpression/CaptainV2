@echo off
setlocal
set "ROOT=%~dp0"
set "JDK=%ROOT%jdk\jdk-21.0.11+10"
if not exist "%ROOT%bin\com\geomind\hdc\GeomindServer.class" (
  call "%ROOT%build.cmd" || exit /b 1
)
echo Starting Geomind web interface...  (Ctrl-C to stop)
"%JDK%\bin\java.exe" -cp "%ROOT%bin" com.geomind.hdc.GeomindServer %*
endlocal
