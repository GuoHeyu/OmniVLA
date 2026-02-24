from library.mmWaveRadar.Rhino_Radar_SC import RadarClientThread
import paramiko
import time
import multiprocessing as mp
from library.multiSensorCollectorSaver_client import *
from lerobot.common.robot_devices.robots.configs import So101RobotConfig


def record_mmwave_ref(directory: str, episode: int = 0, ref_wnd_size=100):
    # SSH connection to Pi for thermal camera server
    PI_IP = So101RobotConfig.raspberry_pi
    USERNAME = "pi"
    PASSWORD = "wireless"
    
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(PI_IP, username=USERNAME, password=PASSWORD)
    print(f"Connected to Pi at {PI_IP} via SSH")
    # Start thermal camera server on Pi
    command = (
        "kill $(lsof -t -i :10020) &"
        "kill -9 $(lsof -t /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0) &"
        "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/mmWaveRadar/Rhino_Radar_SC.py server --host 0.0.0.0 --serial-port /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0 --port 10020 > ~/out3.txt & "
        )
    print(f"Running remote command: {command}")
    stdin, stdout, stderr = ssh.exec_command(command)
    time.sleep(0.5)  # Give servers time to start    

    q: mp.Queue = mp.Queue(maxsize=128)
    stop_event = mp.Event()
    
    # running radar in the main process
    sensors_specs = [
        (RadarClientThread, (PI_IP, 10020, q, None, 5, False, 5, 10e3, 4.2e10, False, False)),  # Radar client thread
    ]
    # spawn one process per sensor
    processes = []
    for cls, init_args in sensors_specs:
        p = mp.Process(
            target=sensor_worker,
            args=(cls, init_args, stop_event),
            name=f"{cls.__name__}-proc"
        )
        p.start()
        processes.append(p)
    
    start_time = time.time()
    ref_raw_rhino_list = np.zeros((ref_wnd_size, 4, 4, 64), dtype=np.int16)
    idx = 0
    try:
        while True:
            try:
                samp = q.get(timeout=0.2)
                ref_raw_rhino_list[idx % ref_wnd_size] = samp.data
                if idx == ref_wnd_size:
                    ref_raw_rhino = np.mean(ref_raw_rhino_list, axis=0)
                    ref_radar_path = f'{directory}/radar_ref_episode_{episode}.npy'
                    np.save(ref_radar_path, ref_raw_rhino)
                    print("Reference Raw saved.")
                    break
                idx += 1
            except Empty:
                continue

    except KeyboardInterrupt:
        print("\nCtrl+C received — shutting down…")
    finally:
        ssh.close()
        # signal all workers to stop
        stop_event.set()
        # terminate child processes
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        print("Shutdown complete.")
        return ref_radar_path


if __name__ == "__main__":
    print(record_mmwave_ref(directory="./library/mmWaveRadar/"))
    
