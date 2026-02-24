param(
  [Parameter(Mandatory=$true)]
  [string]$BusId
)

# must be run as Administrator
usbipd bind --busid $BusId
usbipd attach --wsl --busid $BusId
