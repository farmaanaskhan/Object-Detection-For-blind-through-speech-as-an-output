Object Detection for Blind People (Speech Output)

Real-time object detection using YOLOv3 with spoken feedback that tells the user what objects are in view and where they are (e.g., “top-left chair, center person”). It also supports an on-demand analysis mode that summarizes how often objects were seen during the session. 

✨ Features

Real-time detection on webcam feed using YOLOv3 (COCO classes, 80 categories). 

Spatialized callouts: each detected item is described with position buckets — left/center/right and top/mid/bottom. 

Spoken feedback via gTTS + pydub/ffmpeg (plays an audio sentence describing the scene). 

Analysis mode: press a to pause detection and hear a summary of object counts observed so far; detection resumes automatically afterward. 

Keyboard controls: a = analyze, q = quit (shows total detection time). 

🧱 Tech Stack

Python 3.7+

OpenCV, NumPy, imutils (vision pipeline)

YOLOv3 (yolov3.cfg, yolov3.weights, coco.names)

gTTS, pydub, ffmpeg/ffprobe (TTS + audio playback) 

💻 Requirements

Python environment with the libraries above

ffmpeg installed and available on PATH (or configured via pydub’s AudioSegment.converter and AudioSegment.ffprobe) 

Recommended hardware: Intel i5 or better, 6 GB RAM, 250 GB storage.

🧠 How it works (high level)

Frames from the webcam are converted to a blob and passed through YOLOv3; NMS removes overlapping boxes. 

For each kept detection, the center of the bounding box assigns a position bucket:

X → left / center / right; Y → top / mid / bottom, which is appended to a sentence list. 

The sentence (e.g., “The environment has the following objects: top-mid person, bottom-right chair…”) is synthesized with gTTS and played via pydub/ffmpeg. 

🧪 Notes & Tips

Lighting matters: detection quality drops in dim environments (example in the doc shows a chair sometimes missed due to low light). Ensure good ambient light. 

If you don’t hear audio:

Confirm ffmpeg/ffprobe are installed and paths are correct. 

Ensure your system audio isn’t blocking command-line players.

If the webcam doesn’t open, try cv2.VideoCapture(1) or another index.

📈 Future Enhancements

Offline TTS engine to remove network dependency (alternative to gTTS).

Edge deployment (Jetson/RPi) and model upgrades (YOLOv5/YOLOv8).

Vibration/haptics alongside speech for noisy environments.

👥 Authors

• Md Farmaan Khan  

📚 References

Methodology, implementation details, outputs and screenshots are drawn from the project report (sections: Abstract, Implementation, Code Snippets, Methodology, Output Screens).
