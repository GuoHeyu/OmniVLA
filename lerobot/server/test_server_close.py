import asyncio
import base64
import json
import pickle
from typing import Any, Dict, List, Union

import numpy as np
import websockets
import struct
import time
try:
    import orjson as _json
    dumps = _json.dumps; loads = _json.loads
except Exception:
    import json as _json
    dumps = lambda o: _json.dumps(o, separators=(",", ":")).encode("utf-8")
    loads = _json.loads

class PolicyServer:
    def __init__(self, policy, host="0.0.0.0", port=12345):
        self.policy = policy
        self.host = host
        self.port = port

    def serialize_obs(self, obs: Dict[str, Union[np.ndarray, List[str]]]) -> str:
        serialized = {}
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                serialized[key] = {
                    "type": "numpy",
                    "data": base64.b64encode(pickle.dumps(value)).decode("utf-8"),
                    "dtype": str(value.dtype),
                    "shape": value.shape,
                }
            elif isinstance(value, list):
                serialized[key] = {"type": "list", "data": value}
            else:
                raise ValueError(f"Unsupported data type for key {key}: {type(value)}")

        return json.dumps(serialized)

    def deserialize_obs(self, data: str) -> Dict[str, Union[np.ndarray, List[str]]]:
        serialized = json.loads(data)
        obs = {}

        for key, value in serialized.items():
            if value["type"] == "numpy":
                array_data = pickle.loads(base64.b64decode(value["data"]))
                obs[key] = array_data
            elif value["type"] == "list":
                obs[key] = value["data"]
            elif value["type"] == "string":
                obs[key] = value["data"]
            else:
                raise ValueError(f"Unknown data type: {value['type']}")

        return obs

    def serialize_action(self, action: Any) -> str:
        if isinstance(action, np.ndarray):
            return json.dumps(
                {
                    "type": "numpy",
                    "data": base64.b64encode(pickle.dumps(action)).decode("utf-8"),
                }
            )
        else:
            return json.dumps(
                {
                    "type": "other",
                    "data": base64.b64encode(pickle.dumps(action)).decode("utf-8"),
                }
            )

    def loads_obs(self, buf: bytes) -> dict:
        """Deserialize; ndarray views alias the original buffer (read-only)."""
        n = struct.unpack_from("!I", buf, 0)[0]
        header = loads(buf[4:4+n])
        pos = 4 + n
        out = dict(header["meta"])

        mv_all = memoryview(buf)
        for spec in header["arrays"]:
            nbytes = int(spec["nbytes"])
            mv = mv_all[pos:pos+nbytes]
            arr = np.frombuffer(mv, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"]))
            out[spec["k"]] = arr
            pos += nbytes
        return out

   
    async def handle_client(self, websocket):
        print(f"Client connected from {websocket.remote_address}")
        try:
            async for message in websocket:
                try:
                    obs = self.deserialize_obs(message)

                    action = self.policy(obs)

                    action_data = self.serialize_action(action)
                    await websocket.send(action_data)

                except Exception as e:
                    error_msg = json.dumps({"error": str(e)})
                    await websocket.send(error_msg)
                    print(f"Error processing request: {e}")

        except websockets.exceptions.ConnectionClosed:
            print("Client disconnected")
        except Exception as e:
            print(f"Error in handle_client: {e}")

    async def _handler(self, websocket):
        async for raw in websocket:
            # bytes -> binary dict; str -> legacy JSON (optional)
            t0 = time.perf_counter()
            if isinstance(raw, (bytes, bytearray, memoryview)):
                if raw == 'reset'.encode('utf-8'):
                    self.policy.reset()
                    print("Policy reset called.")
                    return
                obs = self.loads_obs(raw)
                t1 = time.perf_counter()
                print(f"Deserialized observation (bytes) in {(t1 - t0)*1e3:.2f} milliseconds")
            else:
                obs = self.deserialize_obs(raw)
                t1 = time.perf_counter()
                print(f"Deserialized observation (json) in {(t1 - t0)*1e3:.2f} milliseconds")
            action = self.policy(obs)                # __call__ -> act(...)
            t2 = time.perf_counter()
            print(f"Policy inference in {(t2 - t1)*1e3:.2f} milliseconds")
            action_data = self.serialize_action(action)
            await websocket.send(action_data)
            t3 = time.perf_counter()
            print(f"Serialized and sent action in {(t3 - t2)*1e3:.2f} milliseconds")

    async def start_server(self):
        print(f"Starting Policy server on {self.host}:{self.port}")

        server = await websockets.serve(
            self.handle_client, self.host, self.port, 
            ping_interval=20, ping_timeout=10,
            max_size=50 * 1024 * 1024  # Increase max_size to 50MB to handle large observation data
        )

        print("Policy server is running and waiting for connections...")
        await server.wait_closed()

    async def _run(self):
        print(f"Starting Policy server on {self.host}:{self.port}")
        server = await websockets.serve(
            self._handler, self.host, self.port,
            compression=None,  # when server does not support compression, the client will not spend time compressing, save throughput 
            ping_interval=20, ping_timeout=10,
            max_size=50 * 1024 * 1024, max_queue=1
        )
        print("Policy server is running and waiting for connections...")
        await server.wait_closed()

    def run(self):
        # asyncio.run(self.start_server())
        asyncio.run(self._run())

if __name__ == "__main__":
    server = PolicyServer(None, host="0.0.0.0", port=12346)
    server.run()