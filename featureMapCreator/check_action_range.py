import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

def load_and_explore_parquet(file_path):
    """
    Load and explore the contents of a parquet file
    """
    print(f"Loading parquet file: {file_path}")
    print("=" * 60)
    
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} does not exist!")
        return
    
    try:
        # Load the parquet file
        df = pd.read_parquet(file_path)
        
        # Basic information about the dataset
        print(f"Dataset shape: {df.shape}")
        print(f"Number of rows: {len(df)}")
        print(f"Number of columns: {len(df.columns)}")
        print("\n" + "=" * 60)
        
        # Column information
        print("COLUMN INFORMATION:")
        print("-" * 30)
        print("Column names and data types:")
        for col in df.columns:
            dtype = df[col].dtype
            non_null_count = df[col].count()
            null_count = df[col].isnull().sum()
            print(f"  {col:25} | {str(dtype):15} | Non-null: {non_null_count:6} | Null: {null_count:6}")
        
        print("\n" + "=" * 60)
        
        # Display basic statistics for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print("NUMERIC COLUMNS STATISTICS:")
            print("-" * 40)
            print(df[numeric_cols].describe())
            print("\n" + "=" * 60)
        
        # Display first few rows
        print("FIRST 5 ROWS:")
        print("-" * 20)
        print(df.head())
        print("\n" + "=" * 60)
        
        # Display information about object columns (which may contain arrays)
        object_cols = df.select_dtypes(include=['object']).columns
        if len(object_cols) > 0:
            print("OBJECT COLUMNS ANALYSIS:")
            print("-" * 30)
            for col in object_cols:
                sample_value = df[col].iloc[0] if len(df) > 0 else None
                print(f"\n{col}:")
                if isinstance(sample_value, np.ndarray):
                    print(f"  Contains NumPy arrays with shape: {sample_value.shape}")
                    print(f"  Array dtype: {sample_value.dtype}")
                    print(f"  Sample values: {sample_value[:5] if len(sample_value) > 5 else sample_value}")
                elif isinstance(sample_value, list):
                    print(f"  Contains lists with length: {len(sample_value)}")
                    print(f"  Sample values: {sample_value[:5] if len(sample_value) > 5 else sample_value}")
                else:
                    try:
                        unique_vals = df[col].unique()
                        unique_count = len(unique_vals)
                        print(f"  Unique values ({unique_count}):")
                        if unique_count <= 10:
                            print(f"    Values: {list(unique_vals)}")
                        else:
                            print(f"    Sample values: {list(unique_vals[:5])} ... (showing first 5)")
                    except:
                        print(f"  Type: {type(sample_value)}")
                        print(f"  Sample value: {sample_value}")
        
        print("\n" + "=" * 60)
        
        # Check for any array-like or complex data types
        print("COMPLEX DATA TYPES ANALYSIS:")
        print("-" * 35)
        for col in df.columns:
            sample_value = df[col].iloc[0] if len(df) > 0 else None
            if isinstance(sample_value, (list, np.ndarray)):
                if isinstance(sample_value, np.ndarray):
                    print(f"{col}: NumPy array with shape {sample_value.shape} and dtype {sample_value.dtype}")
                else:
                    print(f"{col}: List with {len(sample_value)} elements")
            elif hasattr(sample_value, '__len__') and not isinstance(sample_value, (str, bytes)):
                print(f"{col}: {type(sample_value)} with length {len(sample_value)}")
        
        print("\n" + "=" * 60)
        print("DETAILED SAMPLE DATA:")
        print("-" * 25)
        
        # Show detailed information for first few rows
        for i in range(min(3, len(df))):
            print(f"\nRow {i}:")
            for col in df.columns:
                value = df[col].iloc[i]
                if isinstance(value, np.ndarray):
                    print(f"  {col:20}: {value} (shape: {value.shape})")
                else:
                    print(f"  {col:20}: {value}")
        
        print("\n" + "=" * 60)
        print("EXPLORATION COMPLETE!")
        
        return df
        
    except Exception as e:
        print(f"Error loading parquet file: {e}")
        return None

def analyze_specific_column(df, column_name):
    """
    Analyze a specific column in detail
    """
    if column_name not in df.columns:
        print(f"Column '{column_name}' not found in dataset")
        return
    
    print(f"\nDETAILED ANALYSIS OF COLUMN: {column_name}")
    print("=" * 50)
    
    col_data = df[column_name]
    sample_value = col_data.iloc[0]
    
    if isinstance(sample_value, np.ndarray):
        print(f"Data type: NumPy array")
        print(f"Array shape: {sample_value.shape}")
        print(f"Array dtype: {sample_value.dtype}")
        print(f"Min value across all arrays: {np.min([np.min(arr) for arr in col_data])}")
        print(f"Max value across all arrays: {np.max([np.max(arr) for arr in col_data])}")
        print(f"Mean value across all arrays: {np.mean([np.mean(arr) for arr in col_data])}")
        
        print(f"\nFirst 5 array values:")
        for i in range(min(5, len(col_data))):
            print(f"  Row {i}: {col_data.iloc[i]}")
    else:
        print(f"Data type: {type(sample_value)}")
        print(f"Sample values: {col_data.head().tolist()}")

def visualize_action_element(df, element_index=0, save_plot=True):
    """
    Visualize a specific element of the action arrays over time
    
    Args:
        df: DataFrame containing the action data
        element_index: Index of the element to visualize (0-5 for 6D actions)
        save_plot: Whether to save the plot as an image file
    """
    if 'action' not in df.columns:
        print("Error: 'action' column not found in dataset")
        return
    
    if 'timestamp' not in df.columns:
        print("Warning: 'timestamp' column not found, using frame index instead")
        time_data = df['frame_index'].values
        time_label = 'Frame Index'
    else:
        time_data = df['timestamp'].values
        time_label = 'Time (seconds)'
    
    # Extract the specified element from each action array
    action_element_values = []
    for action_array in df['action']:
        if isinstance(action_array, np.ndarray) and len(action_array) > element_index:
            action_element_values.append(action_array[element_index])
        else:
            print(f"Warning: Invalid action array at some timestep")
            action_element_values.append(np.nan)
    
    # Create the plot
    plt.figure(figsize=(12, 6))
    plt.plot(time_data, action_element_values, linewidth=1.5, alpha=0.8)
    plt.title(f'Action Element {element_index} Over Time', fontsize=18, fontweight='bold')
    plt.xlabel(time_label, fontsize=14)
    plt.ylabel(f'Action[{element_index}] Value', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add some statistics to the plot
    mean_val = np.nanmean(action_element_values)
    std_val = np.nanstd(action_element_values)
    min_val = np.nanmin(action_element_values)
    max_val = np.nanmax(action_element_values)
    
    plt.axhline(y=mean_val, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_val:.3f}')
    
    # Add text box with statistics
    stats_text = f'Mean: {mean_val:.3f}\nStd: {std_val:.3f}\nMin: {min_val:.3f}\nMax: {max_val:.3f}'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.legend(fontsize=12)
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    
    if save_plot:
        plot_filename = f'action_element_{element_index}_over_time.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved as: {plot_filename}")
    
    plt.show()
    
    # Print summary statistics
    print(f"\nStatistics for Action Element {element_index}:")
    print(f"  Mean: {mean_val:.6f}")
    print(f"  Standard deviation: {std_val:.6f}")
    print(f"  Minimum: {min_val:.6f}")
    print(f"  Maximum: {max_val:.6f}")
    print(f"  Range: {max_val - min_val:.6f}")

def visualize_all_action_elements(df, save_plots=True):
    """
    Visualize all 6 elements of the action arrays in a single plot
    """
    if 'action' not in df.columns:
        print("Error: 'action' column not found in dataset")
        return
    
    if 'timestamp' not in df.columns:
        print("Warning: 'timestamp' column not found, using frame index instead")
        time_data = df['frame_index'].values
        time_label = 'Frame Index'
    else:
        time_data = df['timestamp'].values
        time_label = 'Time (seconds)'
    
    # Extract all 6 elements
    action_elements = {i: [] for i in range(6)}
    
    for action_array in df['action']:
        if isinstance(action_array, np.ndarray) and len(action_array) == 6:
            for i in range(6):
                action_elements[i].append(action_array[i])
        else:
            for i in range(6):
                action_elements[i].append(np.nan)
    
    # Create subplot for all elements
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']
    
    for i in range(6):
        axes[i].plot(time_data, action_elements[i], color=colors[i], linewidth=1.5, alpha=0.8)
        axes[i].set_title(f'Action Element {i}', fontweight='bold', fontsize=16)
        axes[i].set_xlabel(time_label, fontsize=14)
        axes[i].set_ylabel(f'Action[{i}] Value', fontsize=14)
        axes[i].grid(True, alpha=0.3)
        axes[i].tick_params(axis='both', which='major', labelsize=12)
        
        # Add mean line
        mean_val = np.nanmean(action_elements[i])
        axes[i].axhline(y=mean_val, color='red', linestyle='--', alpha=0.7)
        
        # Add statistics text
        std_val = np.nanstd(action_elements[i])
        min_val = np.nanmin(action_elements[i])
        max_val = np.nanmax(action_elements[i])
        stats_text = f'μ:{mean_val:.2f}\nσ:{std_val:.2f}'
        axes[i].text(0.02, 0.98, stats_text, transform=axes[i].transAxes, 
                    verticalalignment='top', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_plots:
        plot_filename = 'all_action_elements_over_time.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved as: {plot_filename}")
    
    plt.show()

if __name__ == "__main__":
    # Path to the parquet file
    parquet_file = "episode_000149.parquet"
    
    # Load and explore the dataset
    dataset = load_and_explore_parquet(parquet_file)
    
    # Optional: Save the DataFrame for further analysis
    if dataset is not None:
        print(f"\nDataset loaded successfully and stored in variable 'dataset'")
        print(f"You can now use 'dataset' for further analysis")
        
        # Analyze specific columns in detail
        print("\n" + "=" * 60)
        analyze_specific_column(dataset, "action")
        analyze_specific_column(dataset, "observation.state")
        analyze_specific_column(dataset, "observation.pressure")
        
        # Visualize the first element of action arrays over time
        print("\n" + "=" * 60)
        print("VISUALIZATION: Action Element 0 Over Time")
        print("=" * 60)
        visualize_action_element(dataset, element_index=0, save_plot=True)
        
        # Optional: Visualize all action elements
        print("\n" + "=" * 60)
        print("VISUALIZATION: All Action Elements Over Time")
        print("=" * 60)
        visualize_all_action_elements(dataset, save_plots=True)