import asyncio
import base64
import json
import pickle
from typing import Any, Dict, List, Union
import numpy as np
import websockets
import struct
import time


class PolicyClient:
    def __init__(self, server_host='localhost', server_port=12345):
        self.server_host = server_host
        self.server_port = server_port
        self.websocket = None
        self.loop = None
    
    async def connect_async(self):
        if self.websocket is None:
            uri = f"ws://{self.server_host}:{self.server_port}"
            print(f"Connecting to policy server at {uri}")
            # Increase max_size to 50MB to handle large observation data including extra sensors
            self.websocket = await websockets.connect(uri, max_size=50 * 1024 * 1024)
            print("Connected to policy server")

    async def disconnect_async(self):
        if self.websocket:
            await self.websocket.close()
            self.websocket = None
            print("Disconnected from policy server")
    
    # Synchronous wrappers
    def connect(self):
        if self.loop is None:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.connect_async())
    
    def disconnect(self):
        if self.websocket and self.loop:
            print("We are now exiting...")
            # send exit signal to the server
            self.loop.run_until_complete(self.websocket.send('reset'.encode('utf-8')))
            print("Exit signal sent to the server")
            try:
                self.loop.run_until_complete(self.disconnect_async())
            except Exception as e:
                print(f"Error during disconnect: {e}")
            finally:
                if self.loop and not self.loop.is_closed():
                    self.loop.close()
                self.loop = None
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

if __name__ == "__main__":
    with PolicyClient(server_host='0.0.0.0', server_port=12346) as client:
        print("Policy client is running...")
        try:
            while True:
                time.sleep(1)  # Keep the client running
        except KeyboardInterrupt:
            print("Client interrupted, exiting...")
            client.disconnect()
            print("Client disconnected")
        except Exception as e:
            print(f"Error in PolicyClient: {e}")
            client.disconnect()