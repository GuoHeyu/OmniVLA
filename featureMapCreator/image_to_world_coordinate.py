import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
 
def image_to_world(H, W, h,
                   d_top, d_bottom,
                   d_left, d_right):
    """
    Compute world (x,y,0) coords for each pixel in an H×W image,
    given camera height h and slant distances to center of each edge.
    Assuming the camera is at (0, 0, h) and looking down at the plane z=0.
    
    Returns X, Y, Z arrays of shape (H, W).
    """
    # 1) compute half‐spans on the plane
    y_top    = np.sqrt(max(d_top**2    - h**2, 0.0))
    y_bottom = np.sqrt(max(d_bottom**2 - h**2, 0.0))
    x_left   = np.sqrt(max(d_left**2   - h**2, 0.0))
    x_right  = np.sqrt(max(d_right**2  - h**2, 0.0))

    # 2) set extents
    Xmin, Xmax = -x_left,  x_right
    Ymin, Ymax = y_top, y_bottom


    # 3) normalized grids
    jj = np.linspace(0, 1, W)
    ii = np.linspace(0, 1, H)
    U, V = np.meshgrid(jj, ii)

    # 4) map to world
    X = Xmin + U * (Xmax - Xmin)
    Y = Ymin + V * (Ymax - Ymin)
    Z = np.zeros_like(X)

    return X, Y, Z


def pixel_angles_and_range(X, Y, Z, a, b, h, degrees=False):
    """
    Given pixel-world coordinates X,Y,Z (each H×W),
    and a module at (a, b, h),
    compute per-pixel:
      - R: slant range
      - az: azimuth angle (atan2(dy, dx))
      - el: elevation angle (atan2(dz, sqrt(dx^2+dy^2)))
    If degrees=True, angles are returned in degrees.
    """
    # vector from module to each pixel
    dx = X - a
    dy = Y - b
    dz = Z - h  # typically Z=0, so dz = -h

    # range
    R  = np.sqrt(dx**2 + dy**2 + dz**2)

    # azimuth
    az = -np.arctan2(dx, -dz)

    # elevation
    # horizontal_dist = np.sqrt(dx**2 + dy**2)
    el = np.arctan2(dy, -dz)

    if degrees:
        az = np.degrees(az)
        el = np.degrees(el)

    return R, az, el

def from_mask_to_angle(mask):
    """
    Given a binary mask of shape (H, W)
    use the predefined distances and height value to compute the angles seen from the RADAR
    """
    H, W = mask.shape
    h = 0.9  # camera height in meters
    d_top, d_bottom = 0.96, 0.89
    d_left, d_right = 1.015, 0.956
    X, Y, Z = image_to_world(H, W, h, d_top, d_bottom, d_left, d_right)
    radar_x = 0.025  # RADAR x position in meters
    radar_y = 0.075  # RADAR y position in meters
    _, az, el = pixel_angles_and_range(X, Y, Z, radar_x, radar_y, h, degrees=True)
    # Apply the mask to the angles
    az[~mask] = 0
    el[~mask] = 0
    return az, el


def synthesize_radar_feature_map_fast(mask, radar_feature_map, min_value=0, cmap_name='viridis'):
    """
    A fully vectorized version of synthesize_radar_feature_map:
      - Eliminates Python loops by direct index computation
      - Uses NumPy rint and clipping to map angles to bins
    """
    # Compute az/el angles once
    az, el = from_mask_to_angle(mask)

    # Determine valid pixels
    valid = (mask) & (np.abs(az) <= 60) & (np.abs(el) <= 60)

    # Number of bins and angle step
    N = radar_feature_map.shape[0]
    step = 120.0 / (N - 1)  # e.g., 2° if N=61

    # Vectorized index computation
    idx_az = np.clip(np.rint((az + 60) / step).astype(int), 0, N - 1)
    idx_el = np.clip(np.rint((el + 60) / step).astype(int), 0, N - 1)

    # Build feature map in one shot
    feat_map = np.full(mask.shape, min_value, dtype=radar_feature_map.dtype)
    feat_map[valid] = radar_feature_map[idx_az[valid], idx_el[valid]]

    # Normalize and apply colormap
    vmin, vmax = feat_map.min(), feat_map.max()
    if vmax > vmin:
        normed = (feat_map - vmin) / (vmax - vmin)
    else:
        normed = np.zeros_like(feat_map)
    cmap = cm.get_cmap(cmap_name)
    colored = (cmap(normed)[:, :, :3] * 255).astype(np.uint8)

    return feat_map, colored



if __name__ == "__main__":
    # Example usage:
    H, W = 508, 1017
    h = 0.91                # camera is 90 cm above desk
    d_top, d_bottom = 0.96, 0.89
    d_left, d_right = 1.01, 0.965

    X, Y, Z = image_to_world(H, W, h,
                            d_top, d_bottom,
                            d_left, d_right)
    # plot X, Y, Z to visualize the world coordinates
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(X, cmap='viridis')
    plt.title('X Coordinate')
    plt.colorbar(label='X (m)')
    plt.subplot(1, 3, 2)
    plt.imshow(Y, cmap='viridis')
    plt.title('Y Coordinate')
    plt.colorbar(label='Y (m)')
    plt.subplot(1, 3, 3)
    plt.imshow(Z, cmap='viridis')
    plt.title('Z Coordinate')
    plt.colorbar(label='Z (m)')
    plt.tight_layout()
    plt.savefig("world_coordinates.png")

    radar_x = -0.035
    radar_y = 0.105
    radar_h = h-0.01
    R, az, el = pixel_angles_and_range(X, Y, Z, radar_x, radar_y, radar_h, degrees=True)
    print("R:", R.shape, R[0:10])
    print("Azimuth:", az.shape, az[0:10])
    print("Elevation:", el.shape, el[0:10])
    # Using color maps, you can visualize these angles and ranges.
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(R, cmap='viridis')
    plt.title('Slant Range')
    plt.colorbar(label='Range (m)')
    plt.subplot(1, 3, 2)
    plt.imshow(az, cmap='viridis')
    plt.title('Azimuth Angle')
    plt.colorbar(label='Azimuth (degrees)')
    plt.subplot(1, 3, 3)
    plt.imshow(el, cmap='viridis')
    plt.title('Elevation Angle')
    plt.colorbar(label='Elevation (degrees)')
    plt.tight_layout()
    plt.show()
    plt.savefig("output.png")


    # Now (X[i,j], Y[i,j], Z[i,j]) is the world‐coordinate of pixel (i,j).
