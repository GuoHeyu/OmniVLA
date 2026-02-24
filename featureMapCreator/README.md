# Image preprocessing:

- `convert_png_to_jpg.py`:
    - convert the png to jpg files, as the SAM2 models don't take png inputs
    - rotate, crop the images to only keep the pad area

- `sam_masks_generation.py`:
    - segment all masks for the first frame
        - select the masks to be tracked
        - propagate the masking to the following frames
        - To run this, install [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2), download the models, `cd` this path and then run the `sam_masks_generation.py`

- `image_to_world_coordinate.py`:
    - see comments

# Radar featue map processing:

- main functions: `calculate_range_fft`, `get_2D_feature_map` from `offline_2D_plot.py`
- `get_2D_feature_map` return a feature map with shape of (61, 61), indicating the reflection strength in both azimuth and elevation angles, from -60 to 60 degrees, in 2 degrees step


# Radar use scenario:

1. Capture the reference background and save an npy ref file for subtracting
2. Strayform container, use real time visualization to varify the effectiveness of the setup
3. Gong pin stack the drinks