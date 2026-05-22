@echo off
:: Captain (Cap) -- one click / one command. Starts the chat server and opens it in your browser.
:: Close this window (or Ctrl-C) to stop; it saves the brain on the way out.
setlocal
set "ROOT=%~dp0"
:: bundled portable JDK if present, else a system JDK 17+ on PATH
set "JAVA=%ROOT%jdk\jdk-21.0.11+10\bin\java.exe"
if not exist "%JAVA%" set "JAVA=java"
if not exist "%ROOT%bin\com\geomind\hdc\GeomindServer.class" (
  call "%ROOT%build.cmd" || exit /b 1
)
echo Starting Captain...  a browser tab will open in a moment.
echo Close this window to stop Captain (it saves first).
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process 'http://localhost:8088/'"
"%JAVA%" -cp "%ROOT%bin" com.geomind.hdc.GeomindServer 8088
endlocal
