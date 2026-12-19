import cv2
import mediapipe as mp
import numpy as np
import time
import pygame
from ultralytics import YOLO


# ============================================================
# AI SMART STUDY MONITOR - FINAL V3
# ============================================================


# ============================================================
# 1. AUDIO
# ============================================================

pygame.mixer.pre_init(
    frequency=44100,
    size=-16,
    channels=2,
    buffer=512
)

pygame.mixer.init()

EYE_AUDIO = "sounds/sleepy.wav"
PHONE_AUDIO = "sounds/phone.wav"


def play_alert(audio_file):

    try:

        # Stop previous audio
        pygame.mixer.music.stop()

        pygame.mixer.music.load(audio_file)

        # Start immediately
        pygame.mixer.music.play()

        print("🔊 ALERT:", audio_file)

    except Exception as e:

        print("Audio Error:", e)


# ============================================================
# 2. MEDIAPIPE
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

mp_drawing = mp.solutions.drawing_utils


face_mesh = mp_face_mesh.FaceMesh(

    max_num_faces=1,

    refine_landmarks=True,

    min_detection_confidence=0.55,

    min_tracking_confidence=0.55
)


# ============================================================
# 3. EYE LANDMARKS
# ============================================================

LEFT_EYE = [
    33,
    160,
    158,
    133,
    153,
    144
]


RIGHT_EYE = [
    362,
    385,
    387,
    263,
    373,
    380
]


# ============================================================
# 4. EAR FUNCTION
# ============================================================

def calculate_ear(
    landmarks,
    eye_points,
    width,
    height
):

    points = []

    for index in eye_points:

        x = int(
            landmarks[index].x * width
        )

        y = int(
            landmarks[index].y * height
        )

        points.append(
            np.array([x, y])
        )


    p1, p2, p3, p4, p5, p6 = points


    vertical_1 = np.linalg.norm(
        p2 - p6
    )


    vertical_2 = np.linalg.norm(
        p3 - p5
    )


    horizontal = np.linalg.norm(
        p1 - p4
    )


    if horizontal == 0:

        return 0


    ear = (
        vertical_1 + vertical_2
    ) / (
        2.0 * horizontal
    )


    return ear


# ============================================================
# 5. YOLO
# ============================================================

print()
print("Loading YOLO model...")

model = YOLO("yolo11n.pt")

print("YOLO loaded.")
print()


# ============================================================
# 6. CAMERA
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    print("ERROR: Camera could not be opened.")

    exit()


# Lower resolution = less lag

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)


# ============================================================
# 7. SETTINGS
# ============================================================


# ------------------------------------------------------------
# EYE SETTINGS
# ------------------------------------------------------------

# Initial value.
# Calibration will automatically adjust it.

EAR_THRESHOLD = 0.21


# How long eyes need to stay closed

DROWSY_TIME = 0.7


# Eye detection stability

EYE_REQUIRED_FRAMES = 2


# ------------------------------------------------------------
# PHONE SETTINGS
# ------------------------------------------------------------

# Higher confidence = fewer false detections

PHONE_CONFIDENCE = 0.72


# Only 2 consecutive detections required

PHONE_REQUIRED_FRAMES = 2


# Practically immediate alert

PHONE_TIME = 0.15


# ------------------------------------------------------------
# ALERT SETTINGS
# ------------------------------------------------------------

ALERT_COOLDOWN = 2.0


# ------------------------------------------------------------
# YOLO PERFORMANCE
# ------------------------------------------------------------

# Run YOLO every 2nd frame
# This reduces CPU/GPU load

YOLO_FRAME_SKIP = 2

frame_counter = 0


# ============================================================
# 8. CALIBRATION
# ============================================================

CALIBRATION_TIME = 2.5

calibration_start = time.time()

calibration_values = []

calibration_finished = False


# ============================================================
# 9. EYE STATE
# ============================================================

eyes_closed_start = None

closed_eye_frames = 0

open_eye_frames = 0

drowsiness_alerted = False

last_eye_alert = 0


# ============================================================
# 10. PHONE STATE
# ============================================================

phone_positive_frames = 0

phone_negative_frames = 0

phone_detected = False

phone_start = None

last_phone_alert = 0

best_phone_confidence = 0.0


# ============================================================
# 11. STATISTICS
# ============================================================

study_start = time.time()

drowsy_start = None

phone_usage_start = None

total_drowsy_time = 0

total_phone_time = 0


# ============================================================
# 12. START
# ============================================================

print(
    "=========================================="
)

print(
    "       AI SMART STUDY MONITOR V3"
)

print(
    "=========================================="
)

print()

print(
    "Calibration started..."
)

print(
    "Look normally at the camera."
)

print(
    "Keep your eyes OPEN."
)

print()

print(
    "Press Q to exit."
)

print()


# ============================================================
# 13. MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print(
            "Camera frame error."
        )

        break


    height, width, _ = frame.shape


    # ========================================================
    # MIRROR CAMERA
    # ========================================================

    frame = cv2.flip(
        frame,
        1
    )


    # ========================================================
    # FACE / EYE DETECTION
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    face_results = face_mesh.process(
        rgb
    )


    eye_status = "NO FACE"

    ear_value = 0.0

    eyes_closed = False


    # ========================================================
    # FACE FOUND
    # ========================================================

    if face_results.multi_face_landmarks:

        face_landmarks = (
            face_results.multi_face_landmarks[0]
        )


        landmarks = (
            face_landmarks.landmark
        )


        # ----------------------------------------------------
        # EAR
        # ----------------------------------------------------

        left_ear = calculate_ear(
            landmarks,
            LEFT_EYE,
            width,
            height
        )


        right_ear = calculate_ear(
            landmarks,
            RIGHT_EYE,
            width,
            height
        )


        ear_value = (
            left_ear +
            right_ear
        ) / 2.0


        # ----------------------------------------------------
        # DRAW FACE
        # ----------------------------------------------------

        mp_drawing.draw_landmarks(

            frame,

            face_landmarks,

            mp_face_mesh.FACEMESH_CONTOURS
        )


        # ====================================================
        # CALIBRATION
        # ====================================================

        if not calibration_finished:

            elapsed = (
                time.time()
                - calibration_start
            )


            calibration_values.append(
                ear_value
            )


            remaining = max(
                0,
                CALIBRATION_TIME - elapsed
            )


            cv2.putText(

                frame,

                f"CALIBRATING {remaining:.1f}s",

                (20, 35),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 255),

                2
            )


            cv2.putText(

                frame,

                "Keep eyes OPEN",

                (20, 70),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                (255, 255, 255),

                2
            )


            # Finish calibration

            if elapsed >= CALIBRATION_TIME:

                if len(
                    calibration_values
                ) > 10:

                    normal_ear = np.median(
                        calibration_values
                    )


                    # Adaptive threshold

                    EAR_THRESHOLD = max(

                        0.16,

                        min(

                            0.24,

                            normal_ear * 0.68
                        )
                    )


                calibration_finished = True


                print()
                print(
                    "Calibration complete."
                )


                print(
                    f"Normal EAR: "
                    f"{np.median(calibration_values):.3f}"
                )


                print(
                    f"Eye threshold: "
                    f"{EAR_THRESHOLD:.3f}"
                )


                print()


        # ====================================================
        # EYE DETECTION
        # ====================================================

        else:

            if ear_value < EAR_THRESHOLD:

                closed_eye_frames += 1

                open_eye_frames = 0

            else:

                open_eye_frames += 1

                closed_eye_frames = 0


            # ------------------------------------------------
            # CLOSED
            # ------------------------------------------------

            if (
                closed_eye_frames
                >= EYE_REQUIRED_FRAMES
            ):

                eyes_closed = True

                eye_status = "EYES CLOSED"


            # ------------------------------------------------
            # OPEN
            # ------------------------------------------------

            elif (
                open_eye_frames
                >= EYE_REQUIRED_FRAMES
            ):

                eyes_closed = False

                eye_status = "EYES OPEN"


            else:

                eye_status = "CHECKING"


    # ========================================================
    # DROWSINESS
    # ========================================================

    if calibration_finished:

        # ----------------------------------------------------
        # EYES CLOSED
        # ----------------------------------------------------

        if eyes_closed:

            if eyes_closed_start is None:

                eyes_closed_start = time.time()


            closed_duration = (
                time.time()
                - eyes_closed_start
            )


            # -----------------------------------------------
            # DROWSINESS
            # -----------------------------------------------

            if closed_duration >= DROWSY_TIME:

                eye_status = "DROWSY"


                # Statistics

                if drowsy_start is None:

                    drowsy_start = time.time()


                # -------------------------------------------
                # ONE ALERT PER EYE-CLOSE EPISODE
                # -------------------------------------------

                if not drowsiness_alerted:

                    current_time = time.time()


                    if (
                        current_time
                        - last_eye_alert
                        >= ALERT_COOLDOWN
                    ):

                        print(
                            "😴 DROWSINESS DETECTED!"
                        )


                        play_alert(
                            EYE_AUDIO
                        )


                        last_eye_alert = (
                            current_time
                        )


                        drowsiness_alerted = True


        # ----------------------------------------------------
        # EYES OPEN
        # ----------------------------------------------------

        else:

            # Save drowsy time

            if drowsy_start is not None:

                total_drowsy_time += (
                    time.time()
                    - drowsy_start
                )

                drowsy_start = None


            # Reset timer

            eyes_closed_start = None


            # IMPORTANT:
            # Next eye-close can alert again.

            drowsiness_alerted = False


    # ========================================================
    # PHONE DETECTION
    # ========================================================

    frame_counter += 1


    # Reset confidence display

    best_phone_confidence = 0.0


    # Only run YOLO every N frames

    if (
        frame_counter
        % YOLO_FRAME_SKIP
        == 0
    ):

        yolo_results = model.predict(

            frame,

            conf=PHONE_CONFIDENCE,

            imgsz=416,

            verbose=False
        )


        phone_found_this_frame = False


        for result in yolo_results:

            if result.boxes is None:

                continue


            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )


                confidence = float(
                    box.conf[0]
                )


                class_name = (
                    model.names[
                        class_id
                    ]
                )


                # ONLY CELL PHONE

                if (
                    class_name
                    == "cell phone"
                    and confidence
                    >= PHONE_CONFIDENCE
                ):

                    phone_found_this_frame = True


                    best_phone_confidence = max(

                        best_phone_confidence,

                        confidence
                    )


                    # Bounding box

                    x1, y1, x2, y2 = map(

                        int,

                        box.xyxy[0]
                    )


                    cv2.rectangle(

                        frame,

                        (x1, y1),

                        (x2, y2),

                        (0, 255, 255),

                        2
                    )


                    cv2.putText(

                        frame,

                        f"PHONE {confidence:.2f}",

                        (
                            x1,
                            max(
                                25,
                                y1 - 10
                            )
                        ),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.6,

                        (0, 255, 255),

                        2
                    )


        # ====================================================
        # PHONE STABILITY
        # ====================================================

        if phone_found_this_frame:

            phone_positive_frames += 1

            phone_negative_frames = 0

        else:

            phone_negative_frames += 1

            phone_positive_frames = 0


        # Phone confirmed

        if (
            phone_positive_frames
            >= PHONE_REQUIRED_FRAMES
        ):

            phone_detected = True

        elif (
            phone_negative_frames
            >= 2
        ):

            phone_detected = False


    # ========================================================
    # PHONE ALERT
    # ========================================================

    if phone_detected:

        if phone_start is None:

            phone_start = time.time()


        phone_duration = (
            time.time()
            - phone_start
        )


        # Statistics

        if phone_usage_start is None:

            phone_usage_start = time.time()


        # ----------------------------------------------------
        # IMMEDIATE PHONE ALERT
        # ----------------------------------------------------

        if phone_duration >= PHONE_TIME:

            current_time = time.time()


            if (
                current_time
                - last_phone_alert
                >= ALERT_COOLDOWN
            ):

                print(
                    "📱 PHONE DETECTED!"
                )


                play_alert(
                    PHONE_AUDIO
                )


                last_phone_alert = (
                    current_time
                )


    # ========================================================
    # PHONE REMOVED
    # ========================================================

    else:

        if phone_usage_start is not None:

            total_phone_time += (
                time.time()
                - phone_usage_start
            )

            phone_usage_start = None


        phone_start = None


    # ========================================================
    # STUDY TIME
    # ========================================================

    study_time = (
        time.time()
        - study_start
    )


    hours = int(
        study_time // 3600
    )


    minutes = int(
        (study_time % 3600)
        // 60
    )


    seconds = int(
        study_time % 60
    )


    study_text = (

        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.putText(

        frame,

        f"Eye: {eye_status}",

        (20, 35),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 255, 0),

        2
    )


    cv2.putText(

        frame,

        f"EAR: {ear_value:.3f}",

        (20, 68),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2
    )


    cv2.putText(

        frame,

        f"Threshold: {EAR_THRESHOLD:.3f}",

        (20, 98),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2
    )


    # Phone status

    phone_text = (

        "PHONE DETECTED"

        if phone_detected

        else

        "NO PHONE"
    )


    cv2.putText(

        frame,

        f"Phone: {phone_text}",

        (20, 132),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 255, 255),

        2
    )


    # Phone confidence

    if best_phone_confidence > 0:

        cv2.putText(

            frame,

            f"Phone Conf: "
            f"{best_phone_confidence:.2f}",

            (20, 165),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (255, 255, 255),

            2
        )


    # Study time

    cv2.putText(

        frame,

        f"Study: {study_text}",

        (20, 200),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2
    )


    # Calibration

    calibration_text = (

        "READY"

        if calibration_finished

        else

        "CALIBRATING"
    )


    cv2.putText(

        frame,

        f"System: {calibration_text}",

        (20, 235),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.55,

        (255, 255, 255),

        2
    )


    # ========================================================
    # CAMERA WINDOW
    # ========================================================

    cv2.imshow(

        "AI Smart Study Monitor",

        frame
    )


    # ========================================================
    # QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    if key == ord("q"):

        break


# ============================================================
# FINAL STATISTICS
# ============================================================

if drowsy_start is not None:

    total_drowsy_time += (
        time.time()
        - drowsy_start
    )


if phone_usage_start is not None:

    total_phone_time += (
        time.time()
        - phone_usage_start
    )


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

face_mesh.close()

pygame.mixer.quit()


# ============================================================
# FINAL REPORT
# ============================================================

final_time = (
    time.time()
    - study_start
)


final_hours = int(
    final_time // 3600
)


final_minutes = int(
    (final_time % 3600)
    // 60
)


final_seconds = int(
    final_time % 60
)


print()
print(
    "=========================================="
)

print(
    "          STUDY SESSION REPORT"
)

print(
    "=========================================="
)

print(
    f"Study Time  : "
    f"{final_hours:02d}:"
    f"{final_minutes:02d}:"
    f"{final_seconds:02d}"
)

print(
    f"Drowsy Time : "
    f"{total_drowsy_time:.1f} sec"
)

print(
    f"Phone Time  : "
    f"{total_phone_time:.1f} sec"
)

print(
    "=========================================="
)

print(
    "Session ended."
)