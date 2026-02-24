#!/usr/bin/env python3
import subprocess
import shlex

# ---- Edit this list ----
folder_names = [
    "pi0_mmWave_two_boxes_woSynthesize_wCrop_2_gcr",
    "pi0_mmWave_two_boxes_wSynthesize_wCrop_2_gcr",
    "pi0_cold_drink_example_2_0_gcr", 
    "pi0_cold_drink_example_2_2_gcr", 
    "smolvla_mmWave_two_boxes_woSynthesize_wCrop_2_gcr", 
    "smolvla_mmWave_two_boxes_wSynthesize_wCrop_2_gcr", 
    "smolvla_cold_drink_example_2_0_gcr", 
    "smolvla_cold_drink_example_2_2_gcr"
]

BASE_DIR = "/home/intern2/.cache/huggingface/lerobot/${HF_USER}"

def make_dirs(names):
    for name in names:
        cmd = ['bash', '-lc', f"cd {shlex.quote(BASE_DIR)} && mkdir -p {shlex.quote(name)}"]
        print(">>", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print("[ok]", name)

if __name__ == "__main__":
    if not folder_names:
        print("Fill folder_names first.")
    else:
        make_dirs(folder_names)