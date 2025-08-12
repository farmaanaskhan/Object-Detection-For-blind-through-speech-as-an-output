import numpy as np
import time
import cv2
import os
import subprocess
from gtts import gTTS
from pydub import AudioSegment
from collections import Counter

# Initialize configurations for TTS
AudioSegment.converter = r"C:\Users\DELL\OBJECT_DETECTION_FOR_BLIND_PEOPLE_THROUGH_SPEECH\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\Users\DELL\OBJECT_DETECTION_FOR_BLIND_PEOPLE_THROUGH_SPEECH\ffprobe.exe"

# Load the COCO class labels YOLO was trained on
LABELS = open("coco.names").read().strip().split("\n")
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]
colors = np.random.uniform(0, 255, size=(len(classes), 3))

# Load YOLO model
print("[INFO] Loading YOLO from disk...")
net = cv2.dnn.readNetFromDarknet("yolov3.cfg", "yolov3.weights")
font = cv2.FONT_HERSHEY_PLAIN

# Determine output layer names
ln = net.getLayerNames()
ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]

# Initialize webcam
cap = cv2.VideoCapture(0)

frame_count = 0
object_counter = Counter()  # To count objects

try:
    print("[INFO] Press 'a' for analysis, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Live Feed", frame)

        if not ret:
            print("[ERROR] Failed to read frame from webcam.")
            break

        frame_count += 1

        # Check for 'a' keypress to analyze detected objects
        if cv2.waitKey(1) & 0xFF == ord('a'):
            print("[INFO] Analysis mode activated.")
            if len(object_counter) > 0:
                # Summarize the counts of all detected objects
                analysis_texts = ["Object count analysis:"]
                for obj, count in object_counter.items():
                    analysis_texts.append(f"{obj}: {count} times")
                analysis_summary = ', '.join(analysis_texts)
                print(analysis_summary)

                # Text-to-Speech for Analysis
                tts = gTTS(analysis_summary, lang='en')
                tts.save("analysis.mp3")
                tts_audio = AudioSegment.from_mp3("analysis.mp3")
                tts_audio.export("analysis.wav", format="wav")
                subprocess.run(["ffplay", "-nodisp", "-autoexit", "analysis.wav"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
                os.remove("analysis.mp3")
                os.remove("analysis.wav")

            else:
                print("[INFO] No objects detected yet.")
            print("[INFO] Resuming detection...")

        # Check for 'q' keypress to quit the program
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Exiting program...")
            break

        if frame_count % 60 == 0:  # Process frame every 60 frames
            (H, W) = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
            net.setInput(blob)
            layerOutputs = net.forward(ln)

            boxes = []
            confidences = []
            classIDs = []
            detected_objects = []  # List to store current detected objects with direction

            # Process detections
            for output in layerOutputs:
                for detection in output:
                    scores = detection[5:]
                    classID = np.argmax(scores)
                    confidence = scores[classID]

                    if confidence > 0.5:  # Confidence threshold
                        box = detection[0:4] * np.array([W, H, W, H])
                        (centerX, centerY, width, height) = box.astype("int")
                        x = int(centerX - (width / 2))
                        y = int(centerY - (height / 2))

                        boxes.append([x, y, int(width), int(height)])
                        confidences.append(float(confidence))
                        classIDs.append(classID)

            # Apply non-maxima suppression
            idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.3)

            texts = ["The environment has the following objects:"]
            if len(idxs) > 0:
                for i in idxs.flatten():
                    x, y, w, h = boxes[i]
                    label = str(classes[classIDs[i]])
                    color = colors[classIDs[i]]

                    # Determine direction
                    direction = "center"
                    if x + w / 2 < W / 3:
                        direction = "left"
                    elif x + w / 2 > 2 * W / 3:
                        direction = "right"

                    detected_objects.append(f"{label} on the {direction}")
                    object_counter[label] += 1
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"{label} ({direction})", (x, y + 30), font, 3, color, 3)

            # Speak detections with direction
            if detected_objects:
                texts.extend(detected_objects)
                detection_summary = ', '.join(texts)
                print(detection_summary)

                # Text-to-Speech for Detection
                tts = gTTS(detection_summary, lang='en')
                tts.save("detection.mp3")
                tts_audio = AudioSegment.from_mp3("detection.mp3")
                tts_audio.export("detection.wav", format="wav")
                subprocess.run(["ffplay", "-nodisp", "-autoexit", "detection.wav"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
                os.remove("detection.mp3")
                os.remove("detection.wav")

except KeyboardInterrupt:
    print("[INFO] Program interrupted by user. Exiting...")

finally:
    # Release resources and clean up
    cap.release()
    cv2.destroyAllWindows()

