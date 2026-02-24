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
    def __init__(self, policy, host="0.0.0.0", port=12345, model_path=None):
        self.policy = policy
        self.host = host
        self.port = port
        self.model_path = model_path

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
        # Send model_path info when client first connects
        connection_info = {
            "type": "connection_info",
            "model_path": self.model_path
        }
        await websocket.send(json.dumps(connection_info))
        print(f"Sent connection info with model_path: {self.model_path}")
        
        async for raw in websocket:
            # bytes -> binary dict; str -> legacy JSON (optional)
            t0 = time.perf_counter()
            if isinstance(raw, (bytes, bytearray, memoryview)):
                if raw == 'reset'.encode('utf-8'):
                    self.policy.reset()
                    print("Policy reset called.")
                    continue
                if raw == 'get_model_path'.encode('utf-8'):
                    model_path_info = {
                        "type": "model_path_response",
                        "model_path": self.model_path
                    }
                    await websocket.send(json.dumps(model_path_info))
                    continue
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


class PolicyClient:
    def __init__(self, server_host='localhost', server_port=12345):
        self.server_host = server_host
        self.server_port = server_port
        self.websocket = None
        self.loop = None
        self.model_path = None
        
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
            elif isinstance(value, str):
                serialized[key] = {"type": "string", "data": value}
            else:
                raise ValueError(f"Unsupported data type for key {key}: {type(value)}")

        return json.dumps(serialized)

    def deserialize_action(self, data: str) -> Any:
        action_data = json.loads(data)
        if "error" in action_data:
            raise RuntimeError(f"Server error: {action_data['error']}")
            
        if action_data["type"] == "numpy":
            return pickle.loads(base64.b64decode(action_data["data"]))
        elif action_data["type"] == "other":
            return pickle.loads(base64.b64decode(action_data["data"]))
        else:
            raise ValueError(f"Unknown action type: {action_data['type']}")

    async def connect_async(self):
        if self.websocket is None:
            uri = f"ws://{self.server_host}:{self.server_port}"
            print(f"Connecting to policy server at {uri}")
            # Increase max_size to 50MB to handle large observation data including extra sensors
            self.websocket = await websockets.connect(uri, max_size=50 * 1024 * 1024)
            print("Connected to policy server")
            
            # Receive connection info with model_path
            try:
                connection_response = await self.websocket.recv()
                connection_info = json.loads(connection_response)
                if connection_info.get("type") == "connection_info":
                    self.model_path = connection_info.get("model_path")
                    print(f"Received model_path from server: {self.model_path}")
                else:
                    print("Warning: Did not receive expected connection info from server")
            except Exception as e:
                print(f"Error receiving connection info: {e}")

    async def disconnect_async(self):
        if self.websocket:
            await self.websocket.close()
            self.websocket = None
            print("Disconnected from policy server")

    def dumps_obs(self, obs: dict) -> bytes:
        """Serialize ndarrays + small JSON-able fields into one binary blob."""
        arrays_meta, parts = [], []
        meta = {}

        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                a = np.ascontiguousarray(v)
                mv = memoryview(a).cast("B")            # bytes view (no copy)
                arrays_meta.append({"k": k, "dtype": a.dtype.str, "shape": a.shape, "nbytes": mv.nbytes})
                parts.append(mv)
            else:
                meta[k] = v

        header = {"v": 1, "arrays": arrays_meta, "meta": meta}
        h = dumps(header)                               # bytes
        return b"".join([struct.pack("!I", len(h)), h, *parts])
    
    async def get_action_async(self, obs: Dict[str, Union[np.ndarray, List[str]]]) -> Any:
        if self.websocket is None:
            await self.connect_async()
        # Serialize and send observation
        t0 = time.perf_counter()
        # obs_data = self.serialize_obs(obs)
        obs_data = self.dumps_obs(obs)
        t1 = time.perf_counter()
        print(f"Serializing observation data (bytes) in {(t1 - t0) * 1000:.2f} milliseconds")
        await self.websocket.send(obs_data)
        t2 = time.perf_counter()
        print(f"Sent observation data in {(t2 - t1) * 1000:.2f} milliseconds")
        # Receive and deserialize action
        response = await self.websocket.recv()
        t3 = time.perf_counter()
        print(f"Received action data in {(t3 - t2) * 1000:.2f} milliseconds")
        action = self.deserialize_action(response)
        t4 = time.perf_counter()
        print(f"Deserialized action in {(t4 - t3) * 1000:.2f} milliseconds")
        print(f"Action received: {action.shape if isinstance(action, np.ndarray) else type(action)}")
        return action
    
    # Synchronous wrappers
    def connect(self):
        if self.loop is None:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.connect_async())
    
    def disconnect(self):
        if self.websocket and self.loop:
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
    
    def get_action(self, obs: Dict[str, Union[np.ndarray, List[str]]]) -> Any:
        if self.loop is None:
            self.connect()
        return self.loop.run_until_complete(self.get_action_async(obs))
    
    def get_model_path(self) -> str:
        """Get the model_path from the server. Returns cached value if available."""
        return self.model_path
    
    async def request_model_path_async(self) -> str:
        """Request model_path from server on demand."""
        if self.websocket is None:
            await self.connect_async()
        
        # Send request for model path
        await self.websocket.send('get_model_path'.encode('utf-8'))
        
        # Receive response
        response = await self.websocket.recv()
        response_data = json.loads(response)
        
        if response_data.get("type") == "model_path_response":
            self.model_path = response_data.get("model_path")
            return self.model_path
        else:
            raise RuntimeError("Invalid response for model_path request")
    
    def request_model_path(self) -> str:
        """Synchronous wrapper for requesting model_path from server."""
        if self.loop is None:
            self.connect()
        return self.loop.run_until_complete(self.request_model_path_async())
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

