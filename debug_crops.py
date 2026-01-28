import cv2
import numpy as np
import os
import glob

# ================= CONFIGURATION =================
#INPUT_FOLDER = './input_videos'
INPUT_FOLDER = r"F:/behavior/2025-10_sml-elav-tnt_3hour-videos_annotations/videos_original"
#OUTPUT_FOLDER = './debug_images' 
OUTPUT_FOLDER = r"E:/behavior/2025-10_sml-elav-tnt_3hour-videos_annotations/videos/videos_split/debug_crops"
EXTENSION = '*.avi' 
# PADDING applies ONLY to the outer edges (far left/far right walls)
PADDING = 10 
# =================================================

def debug_video_crop(video_path, output_folder):
    filename = os.path.basename(video_path)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening {filename}")
        return

    # Grab middle frame
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Analysis Logic ---
    col_sums = np.sum(gray, axis=0)
    col_sums_norm = (col_sums / col_sums.max()) * 255

    # 1. Find Center Split (Darkest point in middle)
    center_search_start = int(w * 0.4)
    center_search_end = int(w * 0.6)
    mid_section = col_sums_norm[center_search_start:center_search_end]
    split_x_rel = np.argmin(mid_section)
    split_x = center_search_start + split_x_rel # EXACT CUT LINE

    # 2. Find Outer Edges (Transition to grey)
    divider_intensity = col_sums_norm[split_x]
    threshold = divider_intensity * 1.5
    if threshold < 50: threshold = 50

    # Search LEFT outer edge
    left_outer_edge = 0
    for x in range(split_x, 0, -1):
        if col_sums_norm[x] < threshold and x < (split_x - 50):
            left_outer_edge = x
            break
            
    # Search RIGHT outer edge
    right_outer_edge = w
    for x in range(split_x, w):
        if col_sums_norm[x] < threshold and x > (split_x + 50):
            right_outer_edge = x
            break

    # --- Calculate Coordinates (UPDATED) ---
    
    # LEFT CROP: Start at outer edge - padding, End at EXACT split_x
    lx = max(0, left_outer_edge - PADDING)
    lw = split_x - lx 
    
    # RIGHT CROP: Start at EXACT split_x, End at outer edge + padding
    rx = split_x 
    rw = min(w, right_outer_edge + PADDING) - rx
    
    # --- Visualization ---
    debug_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Draw Center Split Line (Blue)
    cv2.line(debug_img, (split_x, 0), (split_x, h), (255, 0, 0), 2)

    # Draw Left Crop Area (Green Box)
    # Ends exactly at split_x (width = lw)
    cv2.rectangle(debug_img, (lx, 0), (lx + lw, h), (0, 255, 0), 2)

    # Draw Right Crop Area (Red Box)
    # Starts exactly at split_x (rx)
    cv2.rectangle(debug_img, (rx, 0), (rx + rw, h), (0, 0, 255), 2)
    
    # Labels
    cv2.putText(debug_img, "Center Cut", (split_x - 40, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    output_path = os.path.join(output_folder, f"debug_{filename}.jpg")
    cv2.imwrite(output_path, debug_img)
    print(f"Saved: {output_path}")

def main():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
    video_files = glob.glob(os.path.join(INPUT_FOLDER, EXTENSION))
    for vid in video_files:
        debug_video_crop(vid, OUTPUT_FOLDER)

if __name__ == "__main__":
    main()