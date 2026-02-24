#!/usr/bin/env python3

import csv
import math
import sys
import threading
import time
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np
import serial
from matplotlib import animation, patches
from matplotlib.backend_bases import MouseButton
from mpl_toolkits.axes_grid1 import make_axes_locatable

import os
# Add the absolute path to the target folder
thermal_camera_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../library/thermalCamera'))
if thermal_camera_path not in sys.path:
    sys.path.append(thermal_camera_path)

import irpythermal
import utils

# --- Fixed parameters section ---
# Set your fixed parameters here
class FixedArgs:
    rawcam = True  # True to use raw camera
    device = None   # e.g., '0' or '/dev/video0' or camera path, or None
    offset = None   # e.g., 0.0 or None
    lockin = None   # e.g., 1.0 (Hz) or None
    port = None     # e.g., 'COM3' or '/dev/ttyUSB0' or None
    integration = None  # e.g., 2.0 (seconds) or None
    file = None     # e.g., 'data.npy' or None
    # Fixed display and annotation parameters
    exposure_auto = True
    exposure_auto_type = 'ends'
    exposure_T_min = 0.0
    exposure_T_max = 50.0
    exposure_T_margin = 2.0
    draw_temp = False
    colormap = 1  # index in CMAP_NAMES
    roi = ((0, 0), (0, 0))
    diff_enabled = False
    diff_annotation_enabled = False
    diff_frame = None  # will be set after frame shape is known
    paused = False
    csv_filename = None

# Example: Uncomment and set these as needed
# class FixedArgs:
#     rawcam = True
#     device = '0'
#     offset = 0.0
#     lockin = 1.0
#     port = 'COM3'
#     integration = 2.0
#     file = 'data.npy'

args = FixedArgs()
# --- End fixed parameters section ---

CMAP_NAMES = [
    "inferno",
    "plasma",
    "coolwarm",
    "cividis",
    "jet",
    "nipy_spectral",
    "binary",
    "gray",
    "tab10",
]


class AppState:
    def __init__(self, args) -> None:
        """Set up a default application state."""
        self.fps = 40
        self.exposure = {
            "auto": args.exposure_auto,
            "auto_type": args.exposure_auto_type,
            "T_min": args.exposure_T_min,
            "T_max": args.exposure_T_max,
            "T_margin": args.exposure_T_margin,
        }
        self.draw_temp = args.draw_temp

        # Choose the camera class
        self.camera: irpythermal.Camera
        self.lockin = False

        if args.file and args.file.endswith(".npy"):
            self.camera = irpythermal.CameraEmulator(args.file)
        else:
            camera_kwargs = {}
            if args.rawcam:
                camera_kwargs["camera_raw"] = True
            if args.device:
                camera_path = args.device
                cv2_cam = cv2.VideoCapture(camera_path)
                camera_kwargs["video_dev"] = cv2_cam
            if args.offset:
                camera_kwargs["fixed_offset"] = args.offset

            if args.lockin:
                self.lockin = True
                self.draw_temp = False
                # check if all lock-in thermometry options are provided
                if not args.port or not args.integration:
                    print(
                        "Error: lock-in thermometry also requires --port and"
                        " --integration options"
                    )
                    sys.exit(1)

                self.fequency = args.lockin
                self.port = args.port
                self.integration = args.integration

            self.camera = irpythermal.Camera(**camera_kwargs)

        self.cmaps_idx = args.colormap

        # matplotlib.rcParams['toolbar'] = 'None'

        # temporary fake frame
        self.frame = np.full((self.camera.height, self.camera.width), 25.0)
        self.quad_frame = np.full((self.camera.height, self.camera.width), 0.0)
        self.in_phase_frame = np.full((self.camera.height, self.camera.width), 0.0)
        self.lut = None  # will be defined later
        self.start_skips = 2
        self.is_capturing = False
        self.lock = threading.Lock()
        self.lock_in_thread = None

        if self.lockin:
            self.fig, self.axes = plt.subplots(nrows=2, ncols=2, layout="tight")
            axes = self.axes
            self.ax = axes[0][0]
            self.im = axes[0][0].imshow(self.frame, cmap=CMAP_NAMES[self.cmaps_idx])
            im_in_phase = axes[0][1].imshow(self.frame, cmap=CMAP_NAMES[self.cmaps_idx])
            im_quadrature = axes[1][1].imshow(
                self.frame, cmap=CMAP_NAMES[self.cmaps_idx]
            )
            axes[0][0].set_title("Live")
            axes[0][1].set_title("In-phase")
            axes[1][1].set_title("Quadrature")
            divider = make_axes_locatable(axes[0][0])
            divider_in_phase = make_axes_locatable(axes[0][1])
            divider_quadrature = make_axes_locatable(axes[1][1])
            cax = divider.append_axes("right", size="5%", pad=0.05)
            cax_in_phase = divider_in_phase.append_axes("right", size="5%", pad=0.05)
            cax_quadrature = divider_quadrature.append_axes(
                "right", size="5%", pad=0.05
            )
            plt.colorbar(self.im, cax=cax)
            self.cbar_in_phase = plt.colorbar(im_in_phase, cax=cax_in_phase)
            self.cbar_quadrature = plt.colorbar(im_quadrature, cax=cax_quadrature)

            axes[1][0].axis("off")
            status_text = """
        Frame: -,
        Time: -/-,
        Load: -,
        Frequency: -Hz,
        Integration Time: -s
        Serial Port: -
        """
            self.status_text_obj = axes[1][0].text(
                0.05,
                0.95,
                status_text,
                verticalalignment="top",
                horizontalalignment="left",
                transform=axes[1][0].transAxes,
                fontsize=12,
                color="black",
            )

        else:
            self.fig = plt.figure()
            self.ax = plt.gca()
            self.im = self.ax.imshow(self.frame, cmap=CMAP_NAMES[self.cmaps_idx])
            divider = make_axes_locatable(self.ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.colorbar(self.im, cax=cax)

        try:
            self.fig.canvas.set_window_title("Thermal Camera")
        except:
            # does not work on windows
            pass

        self.annotations = utils.Annotations(self.ax, patches)
        self.temp_annotations = {
            "std": {"Tmin": "lightblue", "Tmax": "red", "Tcenter": "yellow"},
            "user": {},
        }

        # Add the patch to the Axes
        self.roi = args.roi

        self.paused = args.paused
        self.update_colormap = True
        self.diff = {
            "enabled": args.diff_enabled,
            "annotation_enabled": args.diff_annotation_enabled,
            "frame": np.zeros(self.frame.shape) if args.diff_frame is None else args.diff_frame,
        }

        self.csv_filename = args.csv_filename
        self.mouse_action_pos = (0, 0)
        self.mouse_action = None


app_state = AppState(args)


def log_annotations_to_csv(annotation_frame) -> None:
    anns_data = []
    for ann_type in ["std", "user"]:
        for ann_name in app_state.temp_annotations[ann_type]:
            pos = app_state.annotations.get_pos(ann_name)
            val = round(app_state.annotations.get_val(ann_name, annotation_frame), 2)
            anns_data += [pos[0], pos[1], val]  # store each position and value
    if app_state.csv_filename is not None:
        with open(app_state.csv_filename, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now()] + anns_data)


def get_lockin_frame(freq, port, integration):
    """
    Perform all of the lock-in thermometry operations.

    Returns the in-phase and quadrature frames after the integration time is up, while
    controlling the load via serial communication based on the period of the signal.
    """
    try:
        ser = serial.Serial(port, 115200)  # Open the serial port
    except serial.SerialException as exc:
        print(f"Error: could not open serial port {port} ({exc})")
        sys.exit(1)

    start_time = time.time()
    in_phase_sum = np.zeros((app_state.camera.height, app_state.camera.width))
    quadrature_sum = np.zeros((app_state.camera.height, app_state.camera.width))
    total_frames = 0

    # Calculate the period of the signal
    period = 1.0 / freq
    half_period = period / 2.0  # Toggle every half period
    load_on = True  # Track whether the load is on or off
    last_toggle_time = start_time  # Track the last time we toggled the load

    while (time.time() - start_time) < integration:
        current_time = time.time() - start_time  # Time since the loop started
        ret, raw_frame = app_state.camera.read()
        info, lut = app_state.camera.info()

        app_state.frame = app_state.camera.convert_to_frame(raw_frame, lut)

        if not ret:
            print("Error: could not read frame from camera")
            sys.exit(1)

        total_frames += 1

        # if(total_frames % 10 == 0):
        # print(f'Frame: {total_frames}, Time: {current_time:.2f}/{integration:.2f}')
        if True:
            app_state.status_text = f"""
Frame: {total_frames},
Time: {current_time:.2f}/{integration:.2f},
Load: {load_on},
Frequency: {freq:.2f}Hz,
Integration Time: {integration:.2f}s
Serial Port: {port}
"""

        # Check if a half period has passed (i.e., time to toggle the load)
        if current_time - (last_toggle_time - start_time) >= half_period:
            # Toggle the load state
            if load_on:
                ser.write(b"0\n")  # Send 0 to turn the load off
                load_on = False
            else:
                ser.write(b"1\n")  # Send 1 to turn the load on
                load_on = True

            # print(f'Load state: {load_on}, Time: {current_time}')  # debugging

            # Update the last toggle time
            last_toggle_time += half_period

        # Calculate the phase angle based on the current time and frequency
        phase = 2 * math.pi * freq * current_time

        # Calculate sine and cosine factors
        sin_weight = 2 * math.sin(phase)
        cos_weight = -2 * math.cos(phase)

        # print(f"time: {current_time}, phase: {phase}"
        #       f", sin: {sin_weight}, cos: {cos_weight} , load: {load_on}")

        # Multiply the frame by sin and cos to get in-phase and quadrature components
        in_phase = raw_frame * sin_weight
        quadrature = raw_frame * cos_weight

        # Accumulate the sums
        in_phase_sum += in_phase
        quadrature_sum += quadrature

        if not app_state.is_capturing:
            break

    ser.write(b"0\n")
    ser.close()

    # After integration time, normalize by the total frames (optional)
    in_phase_sum /= total_frames
    quadrature_sum /= total_frames

    return in_phase_sum, quadrature_sum


def capture_lock_in():
    while app_state.is_capturing:
        in_phase, quad = get_lockin_frame(
            app_state.fequency, app_state.port, app_state.integration
        )
        if in_phase is not None and quad is not None:
            with app_state.lock:
                app_state.in_phase_frame = in_phase
                app_state.quad_frame = quad


def start_capture():
    app_state.is_capturing = True
    thread = threading.Thread(target=capture_lock_in)
    thread.start()
    return thread


def stop_capture(thread):
    app_state.is_capturing = False
    if thread is not None:
        thread.join()


def animate_func(_frame: int) -> None:
    if app_state.lockin and app_state.start_skips > 0:
        app_state.frame = app_state.camera.get_frame()
        app_state.start_skips -= 1
    elif app_state.lockin:
        if not app_state.is_capturing:
            app_state.lock_in_thread = start_capture()
        # in_phase_frame, quad_frame = get_lockin_frame(fequency, port, integration)
    else:
        app_state.frame = app_state.camera.get_frame()

    if not app_state.paused:
        if app_state.diff["enabled"]:
            show_frame = app_state.frame - app_state.diff["frame"]
        else:
            show_frame = app_state.frame

        if app_state.diff["annotation_enabled"]:
            annotation_frame = app_state.frame - app_state.diff["frame"]
        else:
            annotation_frame = app_state.frame

        app_state.im.set_array(show_frame)
        if app_state.lockin:
            app_state.im_in_phase.set_array(app_state.in_phase_frame)
            app_state.im_quadrature.set_array(app_state.quad_frame)

        app_state.annotations.update(
            app_state.temp_annotations, annotation_frame, app_state.draw_temp
        )

        if app_state.exposure["auto"]:
            app_state.update_colormap = utils.autoExposure(
                app_state.update_colormap, app_state.exposure, show_frame
            )

        # TODO: deal with saving the lock in stuff to a file
        log_annotations_to_csv(annotation_frame)

        if app_state.update_colormap:
            app_state.im.set_clim(
                app_state.exposure["T_min"], app_state.exposure["T_max"]
            )
            app_state.fig.canvas.draw_idle()  # force update all, even with blit=True
            app_state.update_colormap = False
            return []

        if app_state.lockin:
            # adjust the color limits for the in-phase and quadrature frames
            app_state.im_in_phase.set_clim(
                np.min(app_state.in_phase_frame), np.max(app_state.in_phase_frame)
            )
            app_state.im_quadrature.set_clim(
                np.min(app_state.quad_frame), np.max(app_state.quad_frame)
            )
            new_status_text = app_state.status_text
            app_state.status_text_obj.set_text(new_status_text)
            return [
                app_state.im,
                app_state.im_in_phase,
                app_state.im_quadrature,
                app_state.status_text_obj,
            ] + app_state.annotations.get()

    return [app_state.im] + app_state.annotations.get()


def print_help():
    print("""keys:
    'h'      - help
    'q'      - quit
    ' '      - pause, resume
    'd'      - set diff
    'x','c'  - enable/disable diff, enable/disable annotation diff
    'f'      - full screen
    'u'      - calibrate
    't'      - draw min, max, center temperature
    'e'      - remove user temperature annotations
    'w'      - save to file date.png
    'r'      - save raw data to file date.npy
    'v'      - record annotations data to file date.csv
    ',', '.' - change color map
    'a', 'z' - auto exposure on/off, auto exposure type
    'k', 'l' - set the thermal range to normal/high (supported by T2S+/T2L)
    left, right, up, down - set exposure limits

mouse:
    left  button - add Region Of Interest (ROI)
    right button - add user temperature annotation
""")


FILE_NAME_FORMAT = "%Y-%m-%d_%H-%M-%S"


def main() -> None:
    _keep_me_anim = animation.FuncAnimation(
        app_state.fig, animate_func, interval=1000 / app_state.fps, blit=True
    )
    # No mouse or keyboard event connections
    plt.show()
    stop_capture(app_state.lock_in_thread)
    app_state.camera.release()


if __name__ == "__main__":
    main()
