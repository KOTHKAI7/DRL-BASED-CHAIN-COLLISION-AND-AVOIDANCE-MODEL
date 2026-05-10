# Run this in PowerShell as Administrator
# Downloads and installs SUMO, sets SUMO_HOME, updates PATH

$sumoVersion = "1.20.0"
$sumoInstaller = "sumo-win64-$sumoVersion.msi"
$downloadUrl = "https://sumo.dlr.de/releases/$sumoVersion/$sumoInstaller"
$installerPath = "$env:TEMP\$sumoInstaller"

Write-Host "Downloading SUMO $sumoVersion..."
Invoke-WebRequest -Uri $downloadUrl -OutFile $installerPath

Write-Host "Installing SUMO..."
Start-Process msiexec.exe -ArgumentList "/i $installerPath /quiet /norestart" -Wait

# Set SUMO_HOME system environment variable
$sumoHome = "C:\Program Files (x86)\Eclipse\Sumo"
[System.Environment]::SetEnvironmentVariable("SUMO_HOME", $sumoHome, "Machine")

# Add SUMO bin to PATH
$currentPath = [System.Environment]::GetEnvironmentVariable("PATH", "Machine")
if ($currentPath -notlike "*$sumoHome\bin*") {
    [System.Environment]::SetEnvironmentVariable("PATH", "$currentPath;$sumoHome\bin", "Machine")
}

Write-Host "Verifying SUMO installation..."
$env:SUMO_HOME = $sumoHome
$env:PATH = "$env:PATH;$sumoHome\bin"
& sumo --version

Write-Host "SUMO setup complete. SUMO_HOME = $sumoHome"
Write-Host "RESTART YOUR TERMINAL before running anything else."
