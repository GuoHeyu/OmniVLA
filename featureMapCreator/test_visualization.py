import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def quick_visualize_action_element():
    """
    Quick test to visualize the first element of action arrays
    """
    # Load the parquet file
    df = pd.read_parquet("episode_000000.parquet")
    
    # Extract first element from each action array
    action_first_element = []
    timestamps = df['timestamp'].values
    
    for action_array in df['action']:
        action_first_element.append(action_array[0])
    
    # Create the plot with larger fonts
    plt.figure(figsize=(14, 8))
    plt.plot(timestamps, action_first_element, linewidth=2, alpha=0.8, color='blue')
    plt.title('Action Element 0 Over Time', fontsize=20, fontweight='bold')
    plt.xlabel('Time (seconds)', fontsize=16)
    plt.ylabel('Action[0] Value', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tick_params(axis='both', which='major', labelsize=14)
    
    # Add statistics
    mean_val = np.mean(action_first_element)
    plt.axhline(y=mean_val, color='red', linestyle='--', alpha=0.7, linewidth=2, 
                label=f'Mean: {mean_val:.3f}')
    
    plt.legend(fontsize=14)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('action_element_0_visualization.png', dpi=300, bbox_inches='tight')
    print(f"Plot saved as: action_element_0_visualization.png")
    
    # Show statistics
    print(f"\nStatistics for Action Element 0:")
    print(f"  Mean: {mean_val:.6f}")
    print(f"  Std: {np.std(action_first_element):.6f}")
    print(f"  Min: {np.min(action_first_element):.6f}")
    print(f"  Max: {np.max(action_first_element):.6f}")
    
    plt.show()

if __name__ == "__main__":
    quick_visualize_action_element()
