###
# HOW TO USE:
# Run this command in windows PowerShell (not WSL) as Administrator! :
# powershell -ExecutionPolicy Bypass -File "C:\Users\${PC_USER}\Projects\wirelessRobot\reset_usb.ps1"
###

<#
  reset‑usb.ps1 ─ detach & re‑attach selected USB devices to WSL
  • Run from an elevated PowerShell prompt
  • Edit $wanted to list the devices you want inside WSL
#>

$dist   = "Ubuntu-24.04"     #  ← your WSL distro name   (wsl --list)
$limit  = 5                 #  seconds to wait for each attach

# ► EDIT THESE LISTS ◄

# Devices to include (match on any substring in the "DEVICE" column)
$wanted = @(
    "USB2.0_CAM1",                 # 05a3:9230
    "USB-Enhanced-SERIAL CH343",   # 1a86:55d3
    "USB Serial Device",           # 058b:0251
    "ORBBEC Depth Sensor",         # 2bc5:0614
    "USB Cameraÿ"                   # 2bc5:0511
)

# Devices to exclude (match on any substring in the "DEVICE" column)
$excluded = @(
    "2K USB Camera"                # 2bdf:028a
)

#############################################
# helper: grab BUSIDs whose DEVICE matches wanted but not excluded
#############################################
$busIds = usbipd list |
          Select-String '^\d+-\d+' |      # only table body lines
          ForEach-Object {
              $cols = ($_ -split '\s{2,}') # split on ≥2 spaces
              $bus  = $cols[0].Trim()
              $dev  = $cols[2].Trim()
              # Check if device matches any wanted pattern and doesn't match any excluded pattern
              if (($wanted | Where-Object { $dev -like "*$_*" }) -and
                  -not ($excluded | Where-Object { $dev -like "*$_*" })) { 
                  $bus 
              }
          }

if (-not $busIds) {
    Write-Warning "Nothing matched - check your \$wanted list!"
    exit
}

#############################################
# step 1 – detach (ignore errors if already not attached)
#############################################
foreach ($id in $busIds) {
    usbipd detach --busid $id *> $null
}

Start-Sleep 1   # small pause for driver reloads

#############################################
# step 2 – bind (without --force) & attach with timeout
#############################################
foreach ($id in $busIds) {
    Write-Host "Binding $id..."
    usbipd bind --busid $id *> $null      # no --force

    Write-Host "Attaching $id to $dist..."
    $p = Start-Process usbipd `
            -ArgumentList "attach --wsl --busid $id" `
            -PassThru -NoNewWindow

    if (-not $p.WaitForExit($limit * 1000)) {
        Write-Warning "Timed-out on $id - skipping"
        $p | Stop-Process
    } else {
        Write-Host "Yes! $id attached"
    }
}
