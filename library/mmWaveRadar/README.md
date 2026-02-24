# EyeWave


## Files and Folders Description

### Folders
- **/blink_dector**: software module to detect blink events based on eye images. It is used in `ET_dataset.py` to remove data during blinks. The implementation is directly taken from [github repo](https://github.com/pupil-labs/real-time-blink-detection).
- **/basic_tests**: [OPTIONAL] Misc testing scripts for pupil labs glasses and tobii devices. Not central to the project.
- **/helpers**: Misc helper scripts to process radar signal data, from infineon radar SDK.
- **/models**: Trained pytorch models for eye tracking.
- **/radar_sdk_wheels**: Pre-compiled binary packages files of radar SDK and [pupil lab realtime API](https://github.com/pupil-labs/realtime-python-api). Skip donwloading and directly install from these files.


### For pytorch model training.
- **ET_Dataset.py**: Code for processing collected data and create `ET_Dataset` object for pytorch NN model training.
- **ET_NN_Models.py**: Core file, pytorch NN model for radar based eye tracking.
- **ET_NN_Models_ablation.py**: Pytorch NN model for radar based eye tracking, but can turn off beamforming and multi-task learning for the purpose of ablation study.
- **ET_NN_Models_eyeImg.py**: Pytorch NN model for eye image based eye tracking, used for contrastive learning.
- **ET_NN_Models_userID.py**: [OPTIONAL] tested whether radar signals can distinguish different users wearing the glasses. Not used.
- **ET_data_processing_utils.py**: Misc utility functions for data processing.
- **ET_model_calibration.py**: [OPTIONAL] Functions to fine tune a eye tracking model based on calibration data.
- **ET_CL_Models.py**: Pytorch model for contrastive learning.

### To collect data from hardware.
- **Radar_TR24.py**: Code for `Radar` class. It will start a thread to collect radar data frames.
- **EyeTracker_pupil_lab.py**: Code for `EyeTrackerPupilLab` class. It will init a separate process to collect data from pupil lab glasses.
- **EyeTracker_tobii_fusion.py**: Code for `EyeTrackerTobiiFusion`, which collects data from Tobii pro fusion eye tracker.
- **DataCollector.py**: Code for `DataCollector` python class, which creates `EyeTrackerPupilLab` and `Radar` objects. It will start a worker thread to collect data periodically from radar and pupil labs eye cameras.

### Misc other files.
- **PyQt_GUI_widgets.py**: Code for GUI, which shows multiple GUI windows: one window for showing image/video and guide user's gaze, one window to show radar data visualization, one window for front facing camera feed. You can also run it directly to demo a trained eye tracking model.
- **compress_datalists.py**: After collecting a dataset, use this script to compress the stored eye images, in order to minimize the storage space needed. Update `folder_name = "./datasets/XXX"` as you need.
- **get_radar_profile.py**: helper functions to create radar range profiles, by calling functions inside `helpers` folder.
- **main_viz_datalist.py**: script to visualize a data list file collected. Plot radar signals and eye images.
- **CrabRave.mp4**: [OPTIONAL] video file to test our GUI feature. GUI supports playing video, but does not use it during data collection to ensure a uniform gaze distribution.

### Main scripts to run!
- **main_collect_datasets.py**: RUN this script to collect raw data (datalists) from a user. Need to update the parameters in the script and make sure hardware is connected first.
- **main_process_datalist.py**: RUN this script to process collected raw data into a data object ready for pytorch training. Need to update the script to specify the data folder, output filename and which sessions are used for cross-validation.
- **main_train_ablation.py**: RUN this script to train a eye tracking model with beamforming and multi-tasking turned on or off.
- **main_train_multiUser_model.py**: RUN this script to train a eye tracking model using multiple users' data together.
- **main_train_varyAntNum_multiUser.py**: Similar to above, but can change the number of antennas
- **main_eval_model.py**: RUN this script to evaluate the performance of one or more models. Need to update the main function to specify your evaluation goals (uncomment the code to start the evaluation you want).
- **main_plot_results.py**: RUN this script to plot evaluation results figures. This generates most figures we show in the research paper.

- **main_calibrate_and_demo.py**: RUN this script to start demo using a trained eye tracking model. There is option available to add a calibration stage for a better performance, but should not be needed.
- **main_calibrate_and_video.py**: RUN this script to output the front video results with gaze marked on it, using a trained eye tracking model.



## Set up Eyewave on laptop
The packages used by ${PC_USER}'s laptop is stored in `./requirements.txt`. (`pip list --format=freeze > requirements.txt`)

To install packages on a new laptop

1. Create a New Virtual Environment on the New Computer
On the new computer, set up a new virtual environment:
Open Terminal and navigate to the project directory where you want to set up the virtual environment.
```
# Create a new virtual environment:
python -m venv venv
# Activate the virtual environment:
.\venv\Scripts\activate
```
2. Install the Packages from the Requirements File
```
pip install -r requirements.txt
```
This command will install all the packages and their specific versions as they were in the original virtual environment.


NOTE: Radar SDK is not available online, so it is stored inside folder `./radar_sdk_wheels`
```
pip install ./radar_sdk_wheels/ifxradarsdk-3.5.0+8c595dbb-py3-none-win_amd64.whl
```


## Set up data collection / Demo hardware

[Slides showing steps for Pupil Lab Glasses](https://docs.google.com/presentation/d/1E3bM3dk0fLt1MA6tIushko-HGenjYDytdsJncFG3zh8/edit?usp=sharing)


**Steps to set up radar hardware:**
1. Connect radar MCU boards to your computer with USB cables.
2. Run radar testing code. `python Radar_TR24.py`
3. The radar MCU boards should be flashing red and blue LEDs fast. If radar data figure is showing on your computer, then the set up is correct.



## Steps to Collect Datasets
[UPDATE] [Click Here](https://docs.google.com/presentation/d/1l7fOqMnZzaZfEbQq9Nb7v9dXkjZzap_4a1Cu1ldCE5w/edit?usp=sharing) for step-by-step guidance slides

1. Connect radar and pupil lab glasses to your computer correctly (see instructions above.) Also connect a external display to your computer to show markers to guide users' gaze.
2. Update the following information in `main_collect_datasets.py` to the current date, user name, and session_id (remounting times).
    ```
    date = "0806"
    user_name = "yasuo"
    session_id = "0"
    ```
3. Ask the user to wear the glasses (**with head strap tightened!**) and look at the external display connected to your computer. Adjust user's seating to make sure the screen covers the most of field of view of the user.
4. Run `python .\main_collect_datasets.py > test.out`. Multiple GUI windows will show up. Move the window showing `yosemite.jpg` to the external display and make it full screen.  Instruct the user to follow the green marker.
5. Following the instruction shown on the GUI window. Click "Space" key to start data collection. After initial calibration phase, click "Space" key again to start main collection loop. After the green marker sweeps over the screen, you can either rotate your head and kick the "space" again to collect another lopp for better performance or move to next step.
6. After you close all windows, one session of data collection ends. The program will stop and one session of user data has been collected and stored in the `datasets` folder.
7. Ask the user to remove the glasses and remount it again to sample different wearing positions.
8. Repeat from Step 4. The script will automatically detect existing sessions, and increase session_id.

**NOTEs**:
To ensure good performance, the recommended number of session is 24. Then, we use 21 sessions for training and testing, and use the other 3 sessions to test performance after remounting (cross-validation).


## Steps to process raw datalists
We need to process the collect raw data into a data object that is ready for pytorch training.

1. Update `process_new_datalists()` in `main_process_datalists.py` to specify the user name and date of the collected data.
    ```
    def process_new_datalists():
        date = "0806"
        user = "yasuo"
    ```
2. Run `python main_process_datalists.py`. This should output the processed data object as a pickle file `./datasets/processed_data_files_obj_XXX.pkl`


## Steps to train a personalized model
Here we show the steps to train a ML model for a specific user, using `ET_NN_Models.py`.

1. Locate the following code in the main function of `ET_NN_Models.py`.
```
    # New training config
    # Update the following parameters to your saved data obj filename and any model name you want.
    ss_num = 22
    data_obj_filename = "./datasets/processed/processed_data_files_obj_0806_yasuo_"+str(ss_num)+"sets.pkl"
    model_name = "model_pl_disp_1108_yasuo_"+str(ss_num)+"sets"  # pupil lab based, predicting the display location
```
2. Update the `ss_num` and `data_obj_filename` according to how many session you collected and what is the filename you used for the processed data object.
3. Update the `model_name` to any name that helps you remember the model.
3. Run the script with `python ET_NN_Models.py`. The training progress should be printed in your terminal.


### How to monitor training progress.
We use tensorboard to log the training process.
Run the following command in a separate terminal to start tensorboard and click the URL to access the training status from your browser.
```
tensorboard --logdir=models/[you_model_name]
```

## Steps to evaluate a ML model.
Run `python main_eval_model.py` to evaluate the performance of a ML model.

In the main function of the script, we have many different evaluation setups. uncomment any of them according to your purpose.
The code below shows an example of evaluating the testing and xval (remounting) accuracy of the model.
```
    ## Check Model performance
    # Put your model path below.
    model, data_files = load_model_and_data("./models/exp_final/model_pl_disp_0910_adapt_${PC_USER}-train10-oneTime12ss.ckpt")
    # Evaluate the model on the test set (accuracy with no remounting).
    eval_perf(model, data_files, input_type="radar", eval_type="test")
    # Evaluate the model on the xval set (accuracy after remounting).
    eval_perf(model, data_files, input_type="radar", eval_type="xval")
```

## Steps to run a demo with a trained model
If you collected 24 sessions or more following steps above, you should be able to run a demo without calibration for each remounting.

0. Make sure your hardware is properly connected.
1. Update the `load_model_path` to the path of your trained ML model at the end of `PyQt_GUI_widget.py`
```
    # Update the load_model_path to load the model you want to RUN DEMO.
    start_GUI_loop(
        DataCollector(data_filename=None),
        fps=30,
        load_model_path="./models/best_ckpt/model_pl_disp_0820_${PC_USER}_40sets-v2.ckpt",
        guide_density=0.5,
        random_mark=True
        )
```

2. Run `python PyQt_GUI_widgets.py > test.out`. You should see windows showing up for demo. The red circle will mark your gaze direction.

To run demo with extra calibration data, use `main_calibrate_and_demo.py` after updating configurations in the script.

## Train Eyewave on Servers
See another document `dev-server-notes.md`
