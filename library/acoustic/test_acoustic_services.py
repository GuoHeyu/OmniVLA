# orchestrate_collection.py
# pip install psutil opencv-python numpy pyserial
import argparse, os, socket, subprocess, sys, time, platform
import psutil, signal
import multiprocessing as mp
import cv2

# ---- import the client sampler from your service module ----
from featureMapCreator.synthesize_feature_map_for_depth import rotate_and_crop_cv2
from library.acoustic.acoustic_service import AcousticSampler, Sample

DEFAULT_ADDR = ("127.0.0.1", 5555)

def kill_processes_on_port(port: int):
    """Find and kill any process listening on TCP port."""
    killed = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            conns = p.net_connections(kind="inet")
        except (psutil.AccessDenied, psutil.ZombieProcess):
            continue
        for c in conns:
            if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN:
                try:
                    p.terminate()
                    try:
                        p.wait(timeout=2)
                    except psutil.TimeoutExpired:
                        p.kill()
                    killed.append(p.pid)
                except Exception:
                    pass
                break
    if killed:
        print(f"[orchestrator] Killed PIDs on port {port}: {killed}")
    else:
        print(f"[orchestrator] No listeners to kill on port {port} (or no permission).")
    
def kill_processes_on_port_linux(port: int):
    # Try lsof first (prints PIDs only with -t)
    try:
        out = subprocess.check_output(["lsof", "-t", f"-i:{port}"], text=True)
        pids = {int(x) for x in out.split()}
    except subprocess.CalledProcessError:
        pids = set()

    # Fallback to fuser if needed
    if not pids:
        try:
            out = subprocess.check_output(["fuser", "-n", "tcp", str(port)], text=True, stderr=subprocess.DEVNULL)
            pids |= {int(x) for x in out.split()}
        except subprocess.CalledProcessError:
            pass

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue

    # optional: force kill after a short grace period
    for pid in list(pids):
        try:
            os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    print(f"[orchestrator] Killed PIDs on port {port}: {sorted(pids)}" if pids else
          f"[orchestrator] No listeners to kill on port {port}.")

def wait_for_port_open(host: str, port: int, timeout_s: float = 5.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False

def start_server_process(serial_port: str, baud: int, host: str, port: int):
    python = sys.executable
    cmd = [
        python, "-u", "/home/${PC_USER}/Projects/MSRA_robotic_wireless/library/acoustic/acoustic_service.py", "server",
        "--port", serial_port, "--baud", str(baud),
        "--listen", f"{host}:{port}",
    ]
    print("[orchestrator] Starting server:", " ".join(cmd))

    popen_kwargs = dict(stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if platform.system() == "Windows":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        # Linux/Unix: fully detach from our session so it survives after we exit
        popen_kwargs["start_new_session"] = True

    server_proc = subprocess.Popen(cmd, **popen_kwargs)
    # Wait until the TCP port is ready
    ok = wait_for_port_open(host, port, timeout_s=6.0)
    if not ok:
        print("[orchestrator] WARNING: server did not open the port in time.")
    else:
        print("[orchestrator] Server is up.")
    time.sleep(10)
    return server_proc

def client_worker(out_q: mp.Queue, host: str, port: int, stop_evt):
    """Runs AcousticSampler inside a separate process and feeds a shared mp.Queue."""
    sampler = AcousticSampler(
        out_q=out_q,
        host=host, port=port, ma_window=10, showFig=True, visStep=10
    )
    sampler.start()
    try:
        while not stop_evt.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        sampler.stop()
        sampler.join()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-server", type=int, default=0, help="1 = kill old:5555, start a new server; 0 = reuse existing")
    ap.add_argument("--serial", default="/dev/ttyUSB0", help="Serial port for server mode")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--listen", default="127.0.0.1:5555")
    ap.add_argument("--duration", type=float, default=10.0, help="collect seconds (or press q)")
    args = ap.parse_args()

    host, port = args.listen.split(":")[0], int(args.listen.split(":")[1])

    server_proc = None
    if args.start_server:
        kill_processes_on_port_linux(port)
        server_proc = start_server_process(args.serial, args.baud, host, port)

    # Shared queue for frames from client worker
    q: mp.Queue = mp.Queue(maxsize=32)
    stop_evt = mp.Event()

    # Start client worker subprocess
    p = mp.Process(
        target=client_worker,
        args=(q, host, port, stop_evt),
        daemon=True
    )
    p.start()
    print("[orchestrator] Client worker started.")

    # Demo: visualize & FPS in the main process (optional)
    t0 = time.time(); frames = 0
    try:
        i = 0
        while True:
            # stop by time or key
            if args.duration and (time.time() - t0 > args.duration):
                print("[orchestrator] Duration reached.")
                break
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                print("[orchestrator] Quit by key.")
                break

            try:
                s: Sample = q.get(timeout=0.5)
            except Exception:
                continue

            img = s.data
            # import numpy as np
            # np.save(f"./featureMapCreator/test_overlay/frame_{i}.npy", img)
            # i += 1
            if isinstance(img, (bytes, bytearray)) or img is None:
                continue  # non-visual or decode failed

            H, W = img.shape[:2]
            # up = cv2.resize(img, (W*16, H*16), interpolation=cv2.INTER_NEAREST)
            # up_flipped = cv2.flip(up, flipCode=1)
            enlarged = cv2.resize(img, (1600, 1600), interpolation=cv2.INTER_CUBIC)
            enlarged = cv2.flip(enlarged, 1)
            acoustic_feat = rotate_and_crop_cv2(enlarged, angle=30,
                        x0_rel=0.3, x1_rel=0.68,
                        y0_rel=.35, y1_rel=.7)
            # plt.imshow(acoustic_feat, cmap='gray')
            acoustic_feat_resize = cv2.resize(acoustic_feat, (1133, 843), interpolation=cv2.INTER_CUBIC)
            # add a smoothing window to the feature
            # acoustic_smoothed = cv2.GaussianBlur(acoustic_feat_resize, (31, 31), 0)
            cv2.imshow("Viewer (client subprocess)", acoustic_feat_resize)
            frames += 1
    
            now = time.time()
            if now - t0 >= 1.0:
                print(f"FPS: {frames/(now - (now-1)):.2f}")  # simple 1s window
                frames = 0
                t0 = now
    except KeyboardInterrupt:
        print("[orchestrator] Ctrl+C")
    finally:
        # stop client only; keep server alive
        stop_evt.set()
        p.join(timeout=3)
        if p.is_alive():
            p.terminate()
        cv2.destroyAllWindows()
        print("[orchestrator] Client stopped.")
        if server_proc:
            print("[orchestrator] Server left running on", f"{host}:{port}")

if __name__ == "__main__":
    main()
