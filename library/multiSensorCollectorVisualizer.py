#!/usr/bin/env python3
from library.server import HOST
from multiSensorCollectorSaver_client import *
import multiprocessing as mp
from mmWaveRadar.offline_2D_plot import calculate_2D_feature_map_withRef, calculate_range_fft, get_2D_feature_map, calculate_range_fft_tr24, get_2D_feature_map_tr24, range_azimuth_map
from mmWaveRadar.get_radar_profiles import get_range_angle_map_for_Rhino
from ifxradarsdk.fmcw import DeviceFmcw
from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from lerobot.common.robot_devices.robots.configs import So101RobotConfig

def plot_to_cv(data):
    # data.shape == (4, 4, 64)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8), constrained_layout=True)
    for i in range(4):
        for j in range(4):
            axes[i, j].plot(data[i, j], linewidth=1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    canvas = FigureCanvas(fig)
    canvas.draw()
    buf, (w, h) = canvas.print_to_buffer()  # RGBA buffer
    plt.close(fig)                          # ← free the figure
    img = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
    rgb = img[:, :, :3]                     # drop alpha
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def plot_grid_cv2(data, cell_size=(200, 200)):
    h_cell, w_cell = cell_size
    rows = []
    for i in range(4):
        row = []
        for j in range(4):
            arr = data[i, j]
            # mn, mx = arr.min(), arr.max()
            mn, mx = 0, 15e3
            norm = (arr - mn) / (mx - mn) if mx > mn else np.zeros_like(arr)

            img = np.ones((h_cell, w_cell, 3), dtype=np.uint8) * 255

            pts = []
            for k, v in enumerate(norm):
                x = int(k / (len(norm)-1) * (w_cell-1))
                y = int((1 - v) * (h_cell-1))
                pts.append((x, y))
            pts = np.array(pts, dtype=np.int32)

            # blue line
            cv2.polylines(img, [pts], False, (255, 0, 0), 1, cv2.LINE_AA)
            # black boundary
            cv2.rectangle(img, (0, 0), (w_cell-1, h_cell-1), (0, 0, 0), 1)

            row.append(img)
        rows.append(cv2.hconcat(row))
    return cv2.vconcat(rows)

def main(duration: float = None):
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
        # "kill $(lsof -t -i :8002) &"
        # "kill -9 $(lsof -t /dev/v4l/by-id/usb-Xinfrared_T2S+_A_003C2-HFNL1044-video-index0) &"
        # "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/server.py --port 8002 > ~/out1.txt & "
        # "kill $(lsof -t -i :9012) &"
        # "kill -9 $(lsof -t /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0) &"
        # "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/pressureSensor/readPressure_SC.py server --serial-port /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0 --port 9012 > ~/out2.txt &"
        "kill $(lsof -t -i :10020) &"
        "kill -9 $(lsof -t /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0) &"
        "/usr/bin/python3 ~/Desktop/MSRA_robotic_wireless/library/mmWaveRadar/Rhino_Radar_SC.py server --host 0.0.0.0 --serial-port /dev/serial/by-id/usb-FTDI_Dual_RS232-HS-if01-port0 --port 10020 > ~/out3.txt & "
        )
    print(f"Running remote command: {command}")
    stdin, stdout, stderr = ssh.exec_command(command)
    time.sleep(2)  # Give servers time to start    


    q: mp.Queue = mp.Queue(maxsize=8196)
    stop_event = mp.Event()
    

    # Fixed colorbar limits for consistent radar visualization
    radar_vmin = 15e3
    radar_vmax = 2e9 
    # running radar in the main process
    sensors_specs = [
        # (ThermalReaderClient, (HOST, 8002, q)),  # ThermalReaderClient for thermal camera
        # (RadarTR24Sampler, (q, 30, None, "/dev/serial/by-id/usb-Infineon_IFX_CDC-if00", True, 5, -50, -16)),
        (RadarClientThread, (PI_IP, 10020, q, None, 5, True, 5, radar_vmin, radar_vmax, True, False, None)),  # Radar client thread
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

    counters = defaultdict(int)

    # use thread/process pools for writing
    io_pool  = ThreadPoolExecutor(max_workers=2)
    cpu_pool = ProcessPoolExecutor(max_workers=2)

    update_idx_interval = {'radar': 5, 'video': 5, 'depth': 5, 'thermal': 5, 'radar_arm': 5}
    latest_img = {"radar": None, "video": None, "depth": None, "thermal": None}

    # layout params
    rows, cols, pts = 4, 4, 64
    cell_w, cell_h = 300, 200   # bigger cells
    img_w, img_h = cols*cell_w, rows*cell_h
    margin_x, margin_y = 15, 15

    # compute plot area size
    plot_w = cell_w - 2*margin_x
    plot_h = cell_h - 2*margin_y
    xs_rel = np.linspace(0, plot_w-1, pts).astype(np.int32)

    cv2.namedWindow('Radar', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Radar', img_w, img_h)
    # cv2.namedWindow('Thermal',  cv2.WINDOW_NORMAL)

    start_time = time.time()
    ref_fft_list = np.zeros((100, 4, 4, 64), dtype=np.complex128)
    ref_raw_rhino_list = np.zeros((100, 4, 4, 64), dtype=np.int16)
    ref_raw_infineon_list = np.zeros((500, 2, 4, 4, 64), dtype=np.float32)
    need_ref_fft = True # for Infineon radar, first set this to True and face it to the ceiling to collect reference FFT
    radar_moving_wnd_idx = 0
    radar_wnd_size = 5
    radar_window_data = np.zeros((radar_wnd_size, 4, 4, 64), dtype=np.complex128)
    radar_window_raw_data = np.zeros((radar_wnd_size, 4, 4, 64), dtype=np.int16)
    try:
        while True:
            # check for duration expiry
            if duration and (time.time() - start_time) >= duration:
                print("\nDuration reached. Exiting loop…")
                break

            # grab next sample
            try:
                samp = q.get(timeout=0.2)
            except Empty:
                continue

            sensor = samp.sensor
            idx = counters[sensor]
            counters[sensor] += 1


            # dispatch saves
            if sensor in ("radar", "video"):
                # io_pool.submit(save_raw, sensor, idx, samp.data, str(session_dir))
                pass
            else:
                # cpu_pool.submit(save_colormap, sensor, idx, samp.data, str(session_dir))
                pass
            
            if sensor == 'radar' and need_ref_fft:
                # temp_rng_fft = calculate_2D_feature_map_withRef(samp.data, return_fft=True)
                # ref_fft_list[idx % 100] = temp_rng_fft
                ref_raw_rhino_list[idx % 100] = samp.data
                print(f"Collecting reference raw for Rhino radar, idx={idx}")
                if idx == 100:
                    # ref_range_fft = np.mean(ref_fft_list, axis=0)
                    ref_raw_rhino = np.mean(ref_raw_rhino_list, axis=0)
                    np.save('./library/mmWaveRadar/ref_raw_rhino.npy', ref_raw_rhino)
                    # np.save('./library/mmWaveRadar/full_ref_range_fft.npy', ref_fft_list)
                    # np.save('./library/mmWaveRadar/ref_range_fft.npy', ref_range_fft)
                    print("Reference Raw saved.")
                    need_ref_fft = False
            if sensor == 'radar_arm' and need_ref_fft:
                ref_raw_infineon_list[idx % 500] = samp.data
                if idx == 500:
                    ref_raw_infineon = np.mean(ref_raw_infineon_list, axis=0)
                    np.save('./library/mmWaveRadar/ref_raw_infineon_temp.npy', ref_raw_infineon)
                    print("Reference raw infineon saved.")
                    need_ref_fft = False
            if idx % update_idx_interval[sensor] == 0:
                if sensor == "radar":
                    range_bins = np.arange(18, 22, 1)
                    # radar_window_data[radar_moving_wnd_idx] = calculate_range_fft(samp.data)
                    radar_window_raw_data[radar_moving_wnd_idx] = samp.data

                    radar_moving_wnd_idx = (radar_moving_wnd_idx + 1) % radar_wnd_size

                    subtract_ref = True if not need_ref_fft else False 
                    # img = calculate_2D_feature_map_withRef(radar_window_data, range_bins=range_bins, 
                    #                                        subtract_ref=subtract_ref, ref_fft=ref_range_fft if subtract_ref else None)
                    # radar_window_data_mean = np.mean(radar_window_data, axis=0)
                    # radar_window_data_mean -= ref_range_fft if subtract_ref else 0

                    radar_window_raw_data_mean = np.mean(radar_window_raw_data, axis=0)
                    radar_window_raw_data_mean = radar_window_raw_data_mean - ref_raw_rhino if subtract_ref else radar_window_raw_data_mean

                    # data = np.abs(calculate_range_fft(radar_window_raw_data_mean))
                    # min_data = np.min(data, axis=-1)
                    # max_data = np.max(data, axis=-1)
                    # print(min_data.reshape(-1), max_data.reshape(-1))
                    # frame = plot_grid_cv2(data[..., 10:30])
                    # cv2.imshow('Radar', frame)

                    img = get_2D_feature_map(calculate_range_fft(radar_window_raw_data_mean), range_bins=range_bins)
                    print(f"Radar frame {idx} received, shape={img.shape}, vmin={np.min(img):.2e}, vmax={np.max(img):.2e}")
                    print(f"Frame {idx}: vmin={np.min(img):.2e}, vmax={np.max(img):.2e}")
                    
                    # Use fixed min/max values for consistent scaling across all frames
                    # img_min = radar_vmin
                    img_max = radar_vmax
                    img_min = radar_vmin
                    # img_max = np.max([np.max(img), radar_vmax])
                    
                    # Clip the image to the fixed range
                    img_clipped = np.clip(img, img_min, img_max)
                    
                    # Normalize to 0-255 for display using fixed range
                    img_normalized = ((img_clipped - img_min) / (img_max - img_min) * 255).astype(np.uint8)
                    # Apply colormap
                    img_colored = cv2.applyColorMap(img_normalized, cv2.COLORMAP_JET)
                    # Scale up the combined image
                    scale = 4  # 4× larger
                    img_large = cv2.resize(img_colored, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                    cv2.imshow('Radar', img_large)
                if sensor == "video":
                    cv2.imshow('Video', cv2.flip(samp.data, 1))
                elif sensor == "depth":
                    norm = cv2.normalize(
                        samp.data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                    )
                    img = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
                    cv2.imshow('Depth', cv2.flip(img, 0))
                elif sensor == "thermal":
                    img = save_thermal_frame_hq(samp.data, None, colormap='inferno', save=False)
                    cv2.imshow('Thermal', img)

                # print(f"{sensor} frame {idx} received, shape={samp.data.shape}")
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    except KeyboardInterrupt:
        print("\nCtrl+C received — shutting down…")
    finally:
        # signal all workers to stop
        stop_event.set()
        
        cv2.destroyAllWindows()

        # terminate child processes
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)

        # cancel pending I/O & CPU tasks
        io_pool.shutdown(wait=True)
        cpu_pool.shutdown(wait=True)

        print("Shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-sensor data collector with saving capabilities"
    )
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Total data collection time in seconds"
    )
    args = parser.parse_args()
    main(args.duration)
