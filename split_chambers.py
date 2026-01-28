import cv2
import numpy as np
import subprocess
import os
import glob

# ================= CONFIGURATION =================
#INPUT_FOLDER = './input_videos'
INPUT_FOLDER = r"F:/behavior/2025-10_sml-elav-tnt_3hour-videos_annotations/videos_original"
#OUTPUT_FOLDER = './output_videos'
OUTPUT_FOLDER = r"E:/behavior/2025-10_sml-elav-tnt_3hour-videos_annotations/videos/videos_split"

EXTENSION = '*.avi' 

# PADDING applies ONLY to the outer edges (far left/far right walls)
# The center cut remains exact.
PADDING = 10 

# Set to True for Nvidia GPU acceleration (faster)
# Set to False for CPU (slower but max compatibility)
USE_GPU = True

#select encoder
encoder = 'H264'  # Options: 'H264' or 'H265'

# =================================================

def analyze_crop_zones(video_path):
    """
    Analyzes the video to find the exact center split and outer edges.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    # Analyze a frame from the middle of the video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Horizontal Projection (Sum of columns)
    col_sums = np.sum(gray, axis=0)
    col_sums_norm = (col_sums / col_sums.max()) * 255

    # 1. Find Center Split (Darkest valley in the middle)
    center_search_start = int(w * 0.4)
    center_search_end = int(w * 0.6)
    mid_section = col_sums_norm[center_search_start:center_search_end]
    split_x_rel = np.argmin(mid_section)
    split_x = center_search_start + split_x_rel # EXACT CUT POINT

    # 2. Find Outer Edges (Transition from grey to white)
    divider_intensity = col_sums_norm[split_x]
    threshold = divider_intensity * 1.5 
    if threshold < 50: threshold = 50 

    # Find LEFT outer edge
    left_outer_edge = 0
    for x in range(split_x, 0, -1):
        if col_sums_norm[x] < threshold and x < (split_x - 50):
            left_outer_edge = x
            break
            
    # Find RIGHT outer edge
    right_outer_edge = w
    for x in range(split_x, w):
        if col_sums_norm[x] < threshold and x > (split_x + 50):
            right_outer_edge = x
            break

    # 3. Calculate Coordinates
    
    # LEFT CHAMBER: 
    lx = max(0, left_outer_edge - PADDING)
    lw = split_x - lx
    
    # RIGHT CHAMBER:
    rx = split_x
    rw = min(w, right_outer_edge + PADDING) - rx

    return (lx, 0, lw, h), (rx, 0, rw, h)

def process_video_ffmpeg(input_path, output_dir, crop_left, crop_right):
    filename = os.path.basename(input_path)
    name, ext = os.path.splitext(filename)
    
    out_left = os.path.join(output_dir, f"{name}_left{ext}")
    out_right = os.path.join(output_dir, f"{name}_right{ext}")

    lx, ly, lw, lh = crop_left
    rx, ry, rw, rh = crop_right

    # --- Build FFmpeg Command ---
    cmd = ['ffmpeg', '-y']
    
    if USE_GPU: 
        cmd.extend(['-hwaccel', 'cuda'])
        
    cmd.extend(['-i', input_path])

    # FILTER COMPLEX EXPLANATION:
    # 1. [0:v]split=2...      -> Clone input into two streams
    # 2. [left_in]crop=...    -> Crop the left chamber
    # 3. ,hflip               -> FLIP the left chamber horizontally
    # 4. [right_in]crop=...   -> Crop the right chamber (no flip)
    
    filter_str = (
        f"[0:v]split=2[left_in][right_in];"
        f"[left_in]crop={lw}:{lh}:{lx}:{ly},hflip[left_out];"
        f"[right_in]crop={rw}:{rh}:{rx}:{ry}[right_out]"
    )
    
    cmd.extend(['-filter_complex', filter_str])

    # ENCODING SETTINGS:
    # H.264 (YUV420p) - High compatibility, near-lossless quality
    if USE_GPU:
        # NVENC (Hardware)
        if encoder == 'H265':
            encoding_opts = ['-c:v', 'hevc_nvenc', '-preset', 'p7', '-cq', '19', '-pix_fmt', 'yuv420p']
        else:  # H264
            encoding_opts = ['-c:v', 'h264_nvenc', '-preset', 'p7', '-cq', '19', '-pix_fmt', 'yuv420p']
    else:
        if encoder == 'H265': # x265 (CPU)
            encoding_opts = ['-c:v', 'libx265', '-crf', '20', '-preset', 'veryfast', '-pix_fmt', 'yuv420p']
        else:  # x264 (CPU)
            encoding_opts = ['-c:v', 'libx264', '-crf', '17', '-preset', 'veryfast', '-pix_fmt', 'yuv420p']

    # Map outputs
    cmd.extend(['-map', '[left_out]'] + encoding_opts + [out_left])
    cmd.extend(['-map', '[right_out]'] + encoding_opts + [out_right])

    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)

def main():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    video_files = glob.glob(os.path.join(INPUT_FOLDER, EXTENSION))
    
    if not video_files:
        print("No videos found. Please check the INPUT_FOLDER path.")
        return

    print(f"Found {len(video_files)} videos.")
    print(f"Mode: {'GPU (NVENC)' if USE_GPU else 'CPU (x264)'}")
    print(f"Left videos will be horizontally flipped.")
    
    for vid in video_files:
        print(f"Processing: {os.path.basename(vid)}...")
        try:
            crops = analyze_crop_zones(vid)
            if crops is None: 
                print("  > Failed to analyze frame.")
                continue
                
            left_rect, right_rect = crops
            
            # Safety check for small crops
            if left_rect[2] < 50 or right_rect[2] < 50:
                 print(f"  > Warning: Detected crop area is too small. Skipping.")
                 continue

            process_video_ffmpeg(vid, OUTPUT_FOLDER, left_rect, right_rect)
            print(f"  > Success.")
            
        except subprocess.CalledProcessError:
            print(f"  > FFmpeg Error.")
        except Exception as e:
            print(f"  > Error: {e}")

if __name__ == "__main__":
    main()