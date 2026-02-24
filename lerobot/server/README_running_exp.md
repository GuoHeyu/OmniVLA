# Command lines:

## On the sever side:
```shell
cd Grounded-SAM-2; python -m uvicorn grounded_sam2_server_light:app --host 0.0.0.0 --port 3406
```
**Note:** remember to keep the port aligned with what shown in the `grounded_sam2_client.py` in the client side.

```shell
CUDA_VISIBLE_DEVICES=0 python lerobot/server/so101_eval_fast.py --robot.type=so101 --control.type=record --control.fps=50 --control.single_task="Grasp a cold and red block up then put it into box." --control.repo_id=${HF_USER}/smolvla_cold_drink_example_2_2_gcr_eval_1  --control.tags='["tutorial"]' --control.warmup_time_s=0 --control.episode_time_s=30 --control.reset_time_s=0 --control.num_episodes=1 --control.push_to_hub=false --control.policy.path=/home/intern2/.cache/huggingface/lerobot/${HF_USER}/smolvla_cold_drink_example_2_2_gcr/smolvla_cold_drink_example_2_2_gcr/pretrained_model/
```
**Note:** change the prompt; cd `cd /home/intern2/.cache/huggingface/lerobot/${HF_USER}/` to see all models.

## On the client side:
### cold drink inference
```shell
python lerobot/server/so101_client.py --robot.type=so101 --control.type=record --control.fps=50 --control.single_task="Grasp a cold and red block up then put it into box." --control.repo_id=${HF_USER}/smol_cold_200_15k_4t  --control.tags='["tutorial"]' --control.warmup_time_s=0 --control.episode_time_s=100 --control.reset_time_s=0 --control.num_episodes=1 --control.push_to_hub=false --control.synthesize=true --control.crop=true --control.overlay=true --control.prompt='red drink. red block. red rectangular.' --control.detection_interval=20 --control.re_thermal=false > out_test.txt
```

### mmwave inference
```shell
python lerobot/server/so101_client.py --robot.type=so101 --control.type=record --control.fps=50 --control.single_task="Identify which of the two boxes contains a drink, then open it, pick up the drink, and place it into the container." --control.repo_id=${HF_USER}/smol_mmwave_100 --control.tags='["tutorial"]' --control.warmup_time_s=0 --control.episode_time_s=100 --control.reset_time_s=0 --control.num_episodes=1 --control.push_to_hub=false --control.synthesize=true --control.crop=true --control.overlay=true --control.prompt='red drink. cardbox.' --control.detection_interval=20 --control.re_thermal=false > out_test.txt
```

### acoustic phone inference
```shell
python lerobot/server/so101_client.py --robot.type=so101 --control.type=record --control.fps=50 --control.single_task="Use sound to locate the ringing phone. Move clothes or objects covering it to the container." --control.repo_id=${HF_USER}/smol_phone_simple_100 --control.tags='["tutorial"]' --control.warmup_time_s=0 --control.episode_time_s=100 --control.reset_time_s=0 --control.num_episodes=1 --control.push_to_hub=false --control.synthesize=true --control.crop=true --control.overlay=true --control.prompt='white cloth. white towel.' --control.detection_interval=20 --control.re_thermal=false > out_test.txt
```

### daily object inference
```shell
python lerobot/server/so101_client.py --robot.type=so101 --control.type=record --control.fps=50 --control.single_task="Grasp the screwdriver up then put it into container." --control.repo_id=${HF_USER}/pi0_daily_200 --control.tags='["tutorial"]' --control.warmup_time_s=0 --control.episode_time_s=100 --control.reset_time_s=0 --control.num_episodes=1 --control.push_to_hub=false --control.synthesize=true --control.crop=true --control.overlay=true --control.prompt='screwdriver. brown bandage. marker pen. phone. cardbox.' --control.detection_interval=20 --control.re_thermal=false > out_test.txt
```

# What to check:
1. `configuration_smolvla.py` and `configuration_smolvla.py`: chunk size, present_img_keys
2. `so101_eval_fast.py`: OVERLAY
3. `so101_client.py`: extra_sensor_type_list; for mmwave: ref_wnd_size, mmwave_only_first_frame, max_val  