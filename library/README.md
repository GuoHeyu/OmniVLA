If using WSL, we need to bind and attach USB devices from Windows to WSL:
https://learn.microsoft.com/en-us/windows/wsl/connect-usb


In Windows, first run `usbipd list` to get the bus id

then run
```shell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\bind_and_attach.ps1 -BusId 13-2
```
to bind and attach 13-2 to the WSL

Sometimes we need to first attach 13-2 then 13-1, otherwise attaching 13-2 will fail. In that case, first detach 13-1:
```shell
usbipd detach --busid 13-1
```

## Interact with Raspberry Pi:

Connect the raspberry pi with an ethernet cable, and set network sharing:
https://blog.csdn.net/XreqcxoKiss/article/details/115721522

> Note: depends on the ethernet port, specifying share with `Ethernet` or `Ethernet 5`, etc.

Also, sharing the localhost network with the WSL2:
https://chatgpt.com/share/686e2b88-4c34-800e-8d47-f6e5270fd57a

Running `arp -a` and make sure you can see the Raspberry PI IP (`192.168.137.206`, or similar)