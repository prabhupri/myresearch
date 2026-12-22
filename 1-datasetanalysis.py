import os
import cv2
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
def index_dataset(root_dir):
    dataset = []

    for class_name, label in [("Domestic", 0), ("Wild", 1)]:
        class_path = os.path.join(root_dir, class_name)

        for species in os.listdir(class_path):
            species_path = os.path.join(class_path, species)

            for video in os.listdir(species_path):
                if video.endswith((".mp4", ".avi", ".mov")):
                    dataset.append({
                        "path": os.path.join(species_path, video),
                        "class": class_name,
                        "label": label,
                        "species": species
                    })

    return dataset
def extract_video_metadata(video_path):
    print(f"Processing video file: {video_path}")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Warning: Could not open video file {video_path}")
        return None

    # Check if the video has valid frames by trying to read the first frame
    ret, first_frame = cap.read()
    if not ret:
        print(f"Warning: Could not read first frame of video file {video_path} - possibly corrupted or partial file")
        cap.release()
        return None

    # Reset to the beginning of the video
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0

    cap.release()

    return {
        "fps": fps,
        "frames": frame_count,
        "duration": duration,
        "resolution": f"{width}x{height}"
    }

def compute_motion_intensity(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    motion_vals = []

    count = 0
    while count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            motion_vals.append(diff.mean())

        prev_gray = gray
        count += 1

    cap.release()
    return np.mean(motion_vals) if motion_vals else 0

def analyze_dataset(dataset):
    summary = []

    for item in dataset:
        meta = extract_video_metadata(item["path"])
        if meta is None:
            continue

        motion = compute_motion_intensity(item["path"])

        summary.append({
            **item,
            **meta,
            "motion_intensity": motion
        })

    return summary

def save_csv(summary, out_file="dataset_analysis.csv"):
    keys = summary[0].keys()

    with open(out_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)


def generate_statistical_summary(summary):
    # Create a statistical summary of the dataset
    import pandas as pd
    df = pd.DataFrame(summary)
    
    # Numerical statistics
    numerical_cols = ['fps', 'frames', 'duration', 'motion_intensity']
    stats_df = df[numerical_cols].describe()
    
    # Class distribution
    class_dist = df['class'].value_counts()
    
    # Species distribution
    species_dist = df['species'].value_counts()
    
    # Resolution distribution
    resolution_dist = df['resolution'].value_counts()
    
    # Save to separate CSV files
    stats_df.to_csv("dataset_numerical_stats.csv")
    
    class_dist_df = pd.DataFrame({'count': class_dist})
    class_dist_df.to_csv("class_distribution_stats.csv")
    
    species_dist_df = pd.DataFrame({'count': species_dist})
    species_dist_df.to_csv("species_distribution_stats.csv")
    
    resolution_dist_df = pd.DataFrame({'count': resolution_dist})
    resolution_dist_df.to_csv("resolution_distribution_stats.csv")
    
    return stats_df, class_dist, species_dist, resolution_dist

def plot_distribution(summary, root_dir):
    class_count = defaultdict(int)
    species_count = defaultdict(int)

    for s in summary:
        class_count[s["class"]] += 1
        species_count[s["species"]] += 1

    plt.bar(list(class_count.keys()), list(class_count.values()))
    plt.title("Class Distribution")
    plt.savefig(os.path.join(root_dir, "class_distribution.png"))
    plt.close()

    plt.figure(figsize=(10,4))
    plt.bar(list(species_count.keys()), list(species_count.values()))
    plt.xticks(rotation=45)
    plt.title("Species Distribution")
    plt.savefig(os.path.join(root_dir, "species_distribution.png"))
    plt.close()


def plot_additional_visualizations(summary, root_dir):
    # Convert summary to DataFrame for easier manipulation
    df = pd.DataFrame(summary)
    
    # Plot 1: Duration distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df['duration'], bins=30, edgecolor='black')
    plt.xlabel('Duration (seconds)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Video Durations')
    plt.savefig(os.path.join(root_dir, "duration_distribution.png"))
    plt.close()
    
    # Plot 2: FPS distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df['fps'], bins=30, edgecolor='black')
    plt.xlabel('Frames Per Second (FPS)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Frames Per Second')
    plt.savefig(os.path.join(root_dir, "fps_distribution.png"))
    plt.close()
    
    # Plot 3: Frame count distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df['frames'], bins=30, edgecolor='black')
    plt.xlabel('Frame Count')
    plt.ylabel('Frequency')
    plt.title('Distribution of Frame Counts')
    plt.savefig(os.path.join(root_dir, "frame_count_distribution.png"))
    plt.close()
    
    # Plot 4: Motion intensity distribution by class
    plt.figure(figsize=(10, 6))
    for class_name in df['class'].unique():
        class_data = df[df['class'] == class_name]['motion_intensity']
        plt.hist(class_data, alpha=0.7, label=class_name, bins=20)
    plt.xlabel('Motion Intensity')
    plt.ylabel('Frequency')
    plt.title('Distribution of Motion Intensity by Class')
    plt.legend()
    plt.savefig(os.path.join(root_dir, "motion_intensity_by_class.png"))
    plt.close()
    
    # Plot 5: Resolution distribution
    resolution_counts = df['resolution'].value_counts()
    plt.figure(figsize=(12, 6))
    resolutions = [str(res) for res in resolution_counts.index]
    counts = list(resolution_counts.values)
    plt.bar(range(len(resolutions)), counts)
    plt.xlabel('Resolution')
    plt.ylabel('Count')
    plt.title('Distribution of Video Resolutions')
    plt.xticks(ticks=range(len(resolutions)), labels=resolutions, rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(root_dir, "resolution_distribution.png"))
    plt.close()
    
    # Plot 6: Duration vs Motion Intensity scatter plot
    plt.figure(figsize=(10, 6))
    for class_name in df['class'].unique():
        class_data = df[df['class'] == class_name]
        plt.scatter(class_data['duration'], class_data['motion_intensity'], 
                   label=class_name, alpha=0.7)
    plt.xlabel('Duration (seconds)')
    plt.ylabel('Motion Intensity')
    plt.title('Duration vs Motion Intensity by Class')
    plt.legend()
    plt.savefig(os.path.join(root_dir, "duration_vs_motion_intensity.png"))
    plt.close()
    
    # Plot 7: Box plot for numerical features by class
    numeric_cols = ['fps', 'frames', 'duration', 'motion_intensity']
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    for i, col in enumerate(numeric_cols):
        df.boxplot(column=col, by='class', ax=axes[i])
        axes[i].set_title(f'{col} by Class')
        axes[i].set_xlabel('Class')
    
    plt.tight_layout()
    plt.savefig(os.path.join(root_dir, "numerical_features_boxplot.png"))
    plt.close()

if __name__ == "__main__":
    ROOT = r"D:\Animals dataset\Video"

    dataset = index_dataset(ROOT)
    print(f"Total videos found: {len(dataset)}")

    summary = analyze_dataset(dataset)
    save_csv(summary)
    
    # Generate statistical summaries
    generate_statistical_summary(summary)

    # Use current directory for plots instead of root
    import os
    # Create results folder
    results_folder = "1-datasetresult"
    os.makedirs(results_folder, exist_ok=True)
    
    plot_distribution(summary, results_folder)
    
    # Generate additional visualizations
    plot_additional_visualizations(summary, results_folder)

    # Move the main dataset analysis CSV to results folder
    import shutil
    if os.path.exists("dataset_analysis.csv"):
        shutil.move("dataset_analysis.csv", os.path.join(results_folder, "dataset_analysis.csv"))
    
    print("Dataset analysis complete. CSV files and plots saved in 1-datasetresult folder.")