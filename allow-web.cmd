@echo off
:: Opens inbound TCP 8088 so other devices on your WiFi (phone, tablet, other laptop)
:: can reach the Geomind web interface. Run this once; requires administrator.
:: Remove later with:  netsh advfirewall firewall delete rule name="Geomind Web 8088"
netsh advfirewall firewall delete rule name="Geomind Web 8088" >nul 2>&1
netsh advfirewall firewall add rule name="Geomind Web 8088" dir=in action=allow protocol=TCP localport=8088 profile=any
if errorlevel 1 (
  echo FAILED -- run this file as Administrator ^(right-click ^> Run as administrator^).
  pause
  exit /b 1
)
echo OK -- port 8088 is now open to your local network.
