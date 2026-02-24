#!/usr/bin/env python3
"""
Simple test script to check radar serial port connectivity
"""

import serial
import serial.tools.list_ports
import re

def test_serial_ports():
    print("Available serial ports:")
    plist = list(serial.tools.list_ports.comports())
    
    if len(plist) <= 0:
        print("No serial ports found!")
        return
    
    candidate_port = []
    for i, port_info in enumerate(plist):
        port_name = port_info[0]
        port_desc = getattr(port_info, 'description', "No description")
        port_hwid = getattr(port_info, 'hwid', "No hardware ID")
        
        print(f"{i+1}. Port: {port_name}")
        print(f"   Description: {port_desc}")
        print(f"   Hardware ID: {port_hwid}")
        
        if 'RS232-HS' in port_desc:
            candidate_port.append(port_name)
        # sort candidate_ports by the last digit in the port name
        candidate_port.sort(key=lambda x: int(re.search(r'\d+', x).group()))

        # Test if we can open the port
        try:
            ser = serial.Serial(port_name, 9600, timeout=1)
            ser.close()
            print(f"   Status: ✓ Accessible")
        except Exception as e:
            print(f"   Status: ✗ Cannot access - {e}")
        print()
    print("Candidate ports for radar connection:" + str(candidate_port))
    return candidate_port[-1]

if __name__ == "__main__":
    print(test_serial_ports())