import subprocess

def find_video_devices_by_name(target_name="2K USB Camera"):
    try:
        # Optionally run 'v4l2-ctl --list-formats-ext -d /dev/video*' to see available options
        result = subprocess.run(
            ['v4l2-ctl', '--list-devices'],
            text=True,
            capture_output=True,
            check=False
        )
        output = result.stdout
        if result.returncode != 0:
            print("v4l2-ctl exited with error (ignored):")
            print(result.stderr)
    except Exception as e:
        print(f"Unexpected error running v4l2-ctl: {e}")
        return []

    lines = output.strip().splitlines()
    matched_devices = []
    collecting = False

    for line in lines:
        if not line.startswith('\t'):
            if target_name in line:
                collecting = True
            else:
                collecting = False
        elif collecting:
            path = line.strip()
            if path.startswith("/dev/video"):
                matched_devices.append(path)

    return matched_devices

if __name__ == "__main__":
    video_ports = find_video_devices_by_name("2K USB Camera")
    print("Matched video devices:", video_ports)
