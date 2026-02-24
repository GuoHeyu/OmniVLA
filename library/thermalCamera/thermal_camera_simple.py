#!/usr/bin/env python3

import sys
import time
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

# Add the thermal camera path to sys.path
thermal_camera_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../library/thermalCamera'))
if thermal_camera_path not in sys.path:
    sys.path.append(thermal_camera_path)

import irpythermal


class SimpleThermalCamera:
    def __init__(self):
        """Initialize thermal camera with default settings."""
        self.fps = 40
        
        # Initialize camera with raw mode
        self.camera = irpythermal.Camera(camera_raw=True)
        
        # Create matplotlib figure
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = plt.gca()
        
        # Initialize with a dummy frame
        self.frame = np.full((self.camera.height, self.camera.width), 25.0)
        
        # Display the frame with inferno colormap
        self.im = self.ax.imshow(self.frame, cmap='inferno')
        self.ax.set_title('Thermal Camera Feed')
        
        # Add colorbar
        plt.colorbar(self.im, ax=self.ax, fraction=0.046, pad=0.04)
        
        # Auto exposure settings
        self.auto_exposure = True
        self.temp_min = 0.0
        self.temp_max = 50.0
        
        try:
            self.fig.canvas.set_window_title("Simple Thermal Camera")
        except:
            pass  # Not supported on all platforms
    
    def update_frame(self, frame_num):
        """Update the displayed frame."""
        try:
            # Get new frame from camera
            self.frame = self.camera.get_frame()
            
            # Update the display
            self.im.set_array(self.frame)
            
            # Auto-adjust color scale based on frame data
            if self.auto_exposure:
                frame_min = np.min(self.frame)
                frame_max = np.max(self.frame)
                
                # Add small margin
                margin = (frame_max - frame_min) * 0.05
                self.temp_min = frame_min - margin
                self.temp_max = frame_max + margin
                
                self.im.set_clim(self.temp_min, self.temp_max)
            
            return [self.im]
            
        except Exception as e:
            print(f"Error updating frame: {e}")
            return [self.im]
    
    def run(self):
        """Start the thermal camera display."""
        print("Starting thermal camera...")
        print("Close the window to exit.")
        
        # Create animation
        anim = animation.FuncAnimation(
            self.fig, 
            self.update_frame, 
            interval=1000//self.fps,
            blit=True
        )
        
        try:
            plt.show()
        except KeyboardInterrupt:
            print("Interrupted by user")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        try:
            self.camera.release()
            print("Camera released successfully")
        except Exception as e:
            print(f"Error releasing camera: {e}")


def main():
    """Main function to run the simple thermal camera."""
    try:
        thermal_cam = SimpleThermalCamera()
        thermal_cam.run()
    except Exception as e:
        print(f"Error initializing thermal camera: {e}")
        print("Make sure the thermal camera is connected and the drivers are installed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
