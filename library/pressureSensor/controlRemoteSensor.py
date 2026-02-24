import time
import argparse
import paramiko
import winsound
import os


def send_command_remote(fps=1000, duration=60):
    """
    Minimal example to send a command to a remote Raspberry Pi to run a script
    """
    print(f"Connecting to {REMOTE_IP} as {USERNAME}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(REMOTE_IP, username=USERNAME, password=PASSWORD)

    print("Running remote script...")
    stdin, stdout, stderr = ssh.exec_command(f"python3 {REMOTE_SCRIPT_PATH} --port /dev/ttyACM0 \
                             --fps {fps} --duration {duration}")
    return ssh


def get_latest_remote_file(sftp, remote_dir):
    """
    Retrieves the latest .npy file from a remote directory via SFTP.
    """
    files = [f for f in sftp.listdir(remote_dir) if f.endswith('.npy')]
    if not files:
        return None
    latest_file = max(
        files,
        key=lambda x: sftp.stat(os.path.join(remote_dir, x)).st_mtime
    )
    return latest_file


def send_command_remote_RX(duration=60, save=True, en=False, suffix='', fps=1000):
    """
    Sending remote command to run the remote script, with more control over the process:
    - Allows for retrieving the saved data
    - Outputs the stdout and stderr of the remote script
    - Handles Ctrl+C to stop the remote process gracefully
    - Power cycles the USB ports to reset the device
    """
    print(f"Connecting to {REMOTE_IP} as {USERNAME}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(REMOTE_IP, username=USERNAME, password=PASSWORD)

    print("Running remote script...")
    command = f"cd /home/icon/uwb/ && ./venv/bin/python {REMOTE_SCRIPT_PATH} --time {duration} --fps {fps}"
    if save:
        command += f" --save --suffix {suffix}"
    if en:
        command += " --en"

    # Get a pseudo-terminal (PTY) so we can send signals like Ctrl+C
    transport = ssh.get_transport()
    session = transport.open_session()
    session.get_pty()  # PTY is required for Ctrl+C to propagate
    session.exec_command(command)

    # Start progress bar
    total = int(duration * fps)
    start = time.perf_counter()
    last = 0

    try:
        while not session.exit_status_ready():
            elapsed_ms = int((time.perf_counter() - start) * fps)
            if elapsed_ms > total:
                break
            increment = elapsed_ms - last
            if increment > 0:
                last = elapsed_ms
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nInterrupted. Sending Ctrl+C to remote process...")
        session.send("\x03")  # Send Ctrl+C
        while not session.exit_status_ready():
            time.sleep(0.1)
        print("Remote process terminated.")
    finally:
        session.close()

    # Read remote stdout/stderr
    stdout = session.makefile('r')
    stderr = session.makefile_stderr('r')
    print("Output:")
    for line in stdout:
        print(line.strip())
    print("Error:")
    for line in stderr:
        print(line.strip())

    exit_status = session.recv_exit_status()
    if exit_status == 0:
        print("Command executed successfully.")
    else:
        print(f"Command failed with exit status {exit_status}.")

    # Retrieve saved CIR and DIAG files
    sftp = ssh.open_sftp()
    try:
        for subdir in ['diag', 'rx']:
            remote_dir = f"/home/icon/uwb/cir_files/{subdir}/"
            latest_file = get_latest_remote_file(sftp, remote_dir)
            print(f"Latest file in {subdir}: {latest_file}")
            if latest_file is None:
                raise FileNotFoundError(f"No .npy files found in {remote_dir}")
            remote_path = os.path.join(remote_dir, latest_file)
            local_path = os.path.expanduser(f"~/Documents/UWB/Python_code/cir_files/{subdir}/{latest_file}")
            sftp.get(remote_path, local_path)
            sftp.remove(remote_path)
    except Exception as e:
        print(f"Error retrieving files: {e}")
    finally:
        sftp.close()
        # Power cycle the USB ports to reset the device
        ssh.exec_command("sudo uhubctl -l 1-1 -a 0")  # Turn off the power off to the device
        time.sleep(1)
        ssh.exec_command("sudo uhubctl -l 1-1 -a 1")  # Turn on the power to the device
        time.sleep(2)
        ssh.close()
    return ssh


# === Remote Raspberry Pi Configuration ===
REMOTE_IP = "192.168.0.115"
USERNAME = "icon"
PASSWORD = "icon"
REMOTE_SERIAL_PORT = "/dev/ttyACM0"  
REMOTE_SCRIPT_PATH = "UWB_code/remote_runner_speaker.py"


if __name__ == "__main__":
    # === Command Line Arguments ===
    parser = argparse.ArgumentParser(description='CIR Extraction Script')
    parser.add_argument('--save', action='store_true', help='Save the data to file')
    parser.add_argument('--en', action='store_true', help='whether the tag is enable or not')
    parser.add_argument('--suffix', type=str, default='', help='Suffix for filename')
    parser.add_argument('--fps', type=int, default=1000, help='Frames per second for remote speaker')

    args = parser.parse_args()
    SAVE = args.save
    FPS = args.fps
    EN = args.en
    SUFFIX = args.suffix
    SAVING_PATH = './cir_files/'
    duration_time = args.time

    # Execute the remote script
    ssh = send_command_remote(fps=FPS, duration=duration_time)
    winsound.Beep(440, 500)  # send out a beep sound after the remote script is executed