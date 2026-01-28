import subprocess
from pathlib import Path
import time



input_folder = r"E:/behavior/2025-10_sml-elav-tnt_3hour-videos_annotations/videos/"
output_folder = r"output_videos"


ffmpeg_location = r"C:\ProgramData\chocolatey\lib\ffmpeg\tools\ffmpeg\bin\ffmpeg.exe"  # Adjust this path as needed


start_time = time.time()

def split_video_horizontal_nvenc_encode_only(
    input_video,
    output_dir,
    bitrate="12M",
    preset="p4"
):
    input_video = Path(input_video)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    left_out = output_dir / f"{input_video.stem}_left.avi"
    right_out = output_dir / f"{input_video.stem}_right.avi"

    cmd = [
        ffmpeg_location,
        "-y",   # Overwrite output files without asking 
        "-i", str(input_video), #decode input file with CPU decoder (in case of NVidia GPU decoding, add "-c:v h264_cuvid" before "-i")

        # CPU crop (required for mpeg4 input)
        "-filter_complex",
        "[0:v]crop=iw/2:ih:0:0,hflip[left];" #includes flipping of the left half
        "[0:v]crop=iw/2:ih:iw/2:0[right]",

        # LEFT encoding
        "-map", "[left]",
        "-c:v", "h264_nvenc", # Use NVIDIA GPU for encoding (in case of CPU encoding, use "libx264")
        "-preset", preset,
        "-b:v", bitrate,
        str(left_out),

        # RIGHT encoding
        "-map", "[right]",
        "-c:v", "h264_nvenc", # Use NVIDIA GPU for encoding (in case of CPU encoding, use "libx264")
        "-preset", preset,
        "-b:v", bitrate,
        str(right_out),
    ]

    subprocess.run(cmd, check=True)
    return left_out, right_out


#iterate function over files in input_folder
for file in Path(input_folder).iterdir():
    # Only process video files
    if file.suffix.lower() not in ['.mp4', '.avi', '.mov', '.mkv', '.mpeg']:
        continue
    
    input_video = file
    try:
        print(f"Processing {input_video.name}...")
        left, right = split_video_horizontal_nvenc_encode_only(
            input_video,
            output_folder,
            bitrate="12M",
            preset="p4"   # good quality/speed balance
        )
        print(f"Saved: {left}, {right}")
    except Exception as e:
        print(f"Error processing {input_video.name}: {e}")
        continue


end_time = time.time()

print(f"GPU splitting took {(end_time - start_time)/60:.2f} minutes")