"""
FACE DISTANCE + ANGLE ESTIMATOR
================================

Uses:
- MediaPipe Tasks API
- OpenCV
- Pinhole camera model
- Camera calibration
- EMA smoothing

Features:
- Detects multiple faces
- Selects the largest face as primary
- Shows distance from camera
- Shows horizontal angle
- Shows a small dot at the center of each face

Controls:
C -> Calibrate
S -> Save calibration
R -> Reset calibration
Q -> Quit
"""

import cv2
import math
import os
import time

import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================================================
# CONFIGURATION
# =========================================================

REAL_FACE_WIDTH = 0.15

CALIBRATION_DISTANCE = 1.0

CALIBRATION_FILE = "calibration.txt"

DEFAULT_FOCAL_LENGTH = 600.0

ALPHA = 0.2

MODEL_PATH = "blaze_face_short_range.tflite"


# =========================================================
# DISTANCE CALCULATION
# =========================================================

def calculate_distance(
    focal_length,
    real_face_width,
    face_width_pixels
):

    if face_width_pixels <= 0:
        return 0.0

    return (
        focal_length
        * real_face_width
        / face_width_pixels
    )


# =========================================================
# ANGLE CALCULATION
# =========================================================

def calculate_angle(
    face_center_x,
    image_center_x,
    focal_length
):

    angle_radians = math.atan2(
        face_center_x - image_center_x,
        focal_length
    )

    return math.degrees(
        angle_radians
    )


# =========================================================
# CALCULATE FOCAL LENGTH
# =========================================================

def calculate_focal_length(
    known_distance,
    real_face_width,
    face_width_pixels
):

    if real_face_width <= 0:
        return DEFAULT_FOCAL_LENGTH

    if face_width_pixels <= 0:
        return DEFAULT_FOCAL_LENGTH

    return (
        face_width_pixels
        * known_distance
        / real_face_width
    )


# =========================================================
# LOAD FOCAL LENGTH
# =========================================================

def load_focal_length():

    if os.path.exists(
        CALIBRATION_FILE
    ):

        try:

            with open(
                CALIBRATION_FILE,
                "r"
            ) as file:

                value = float(
                    file.read().strip()
                )

            print(
                f"[INFO] Loaded focal length: "
                f"{value:.2f}px"
            )

            return value

        except Exception:

            pass

    print(
        "[INFO] Using default focal length:"
        f" {DEFAULT_FOCAL_LENGTH:.2f}px"
    )

    return DEFAULT_FOCAL_LENGTH


# =========================================================
# SAVE FOCAL LENGTH
# =========================================================

def save_focal_length(
    focal_length
):

    with open(
        CALIBRATION_FILE,
        "w"
    ) as file:

        file.write(
            str(focal_length)
        )

    print(
        f"[SAVED] Focal length: "
        f"{focal_length:.2f}px"
    )


# =========================================================
# MAIN
# =========================================================

def main():

    # -----------------------------------------------------
    # CHECK MODEL
    # -----------------------------------------------------

    if not os.path.exists(
        MODEL_PATH
    ):

        print(
            "[ERROR] MediaPipe model not found!"
        )

        print(
            f"Place '{MODEL_PATH}' "
            "inside the project folder."
        )

        return


    # -----------------------------------------------------
    # LOAD CALIBRATION
    # -----------------------------------------------------

    focal_length = (
        load_focal_length()
    )


    # -----------------------------------------------------
    # CREATE MEDIAPIPE MODEL
    # -----------------------------------------------------

    base_options = (
        python.BaseOptions(
            model_asset_path=MODEL_PATH
        )
    )


    options = (
        vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.5
        )
    )


    detector = (
        vision.FaceDetector.create_from_options(
            options
        )
    )


    # -----------------------------------------------------
    # OPEN CAMERA
    # -----------------------------------------------------

    cap = cv2.VideoCapture(0)


    if not cap.isOpened():

        print(
            "[ERROR] Cannot open webcam."
        )

        return


    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )


    # -----------------------------------------------------
    # VARIABLES
    # -----------------------------------------------------

    previous_distance = None

    last_face_width = None

    previous_time = time.time()


    print(
        "\n===================================="
    )

    print(
        " FACE DISTANCE + ANGLE ESTIMATOR"
    )

    print(
        "===================================="
    )

    print(
        "\nCONTROLS:"
    )

    print(
        "C -> Calibrate"
    )

    print(
        "S -> Save calibration"
    )

    print(
        "R -> Reset calibration"
    )

    print(
        "Q -> Quit"
    )

    print(
        "\nStand exactly 1 meter away "
        "and press C to calibrate."
    )


    # =====================================================
    # MAIN LOOP
    # =====================================================

    while True:

        ret, frame = (
            cap.read()
        )


        if not ret:

            print(
                "[ERROR] Cannot read webcam."
            )

            break


        # -------------------------------------------------
        # FLIP WEBCAM
        # -------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        # -------------------------------------------------
        # FRAME DIMENSIONS
        # -------------------------------------------------

        frame_height, frame_width = (
            frame.shape[:2]
        )


        # -------------------------------------------------
        # CAMERA / IMAGE CENTER
        # -------------------------------------------------

        image_center_x = (
            frame_width / 2
        )


        # -------------------------------------------------
        # CONVERT IMAGE TO MEDIAPIPE FORMAT
        # -------------------------------------------------

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )


        # -------------------------------------------------
        # DETECT FACES
        # -------------------------------------------------

        detection_result = (
            detector.detect(
                mp_image
            )
        )


        faces = []


        # -------------------------------------------------
        # PROCESS DETECTIONS
        # -------------------------------------------------

        for detection in (
            detection_result.detections
        ):

            bbox = (
                detection.bounding_box
            )


            x = bbox.origin_x

            y = bbox.origin_y

            w = bbox.width

            h = bbox.height


            # -------------------------------------------------
            # CLAMP VALUES
            # -------------------------------------------------

            x = max(
                0,
                x
            )

            y = max(
                0,
                y
            )


            w = min(
                w,
                frame_width - x
            )

            h = min(
                h,
                frame_height - y
            )


            if w <= 0 or h <= 0:

                continue


            # -------------------------------------------------
            # CALCULATE FACE CENTER
            # -------------------------------------------------

            face_center_x = (
                x + w / 2
            )

            face_center_y = (
                y + h / 2
            )


            # -------------------------------------------------
            # DISTANCE
            # -------------------------------------------------

            distance = (
                calculate_distance(
                    focal_length,
                    REAL_FACE_WIDTH,
                    w
                )
            )


            # -------------------------------------------------
            # ANGLE
            # -------------------------------------------------

            angle = (
                calculate_angle(
                    face_center_x,
                    image_center_x,
                    focal_length
                )
            )


            # -------------------------------------------------
            # STORE FACE DATA
            # -------------------------------------------------

            faces.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "center_x": face_center_x,
                    "center_y": face_center_y,
                    "distance": distance,
                    "angle": angle
                }
            )


        # =================================================
        # PROCESS PRIMARY FACE
        # =================================================

        if len(faces) > 0:

            # -------------------------------------------------
            # LARGEST FACE FIRST
            # -------------------------------------------------

            faces.sort(
                key=lambda face:
                face["w"] * face["h"],
                reverse=True
            )


            primary_face = (
                faces[0]
            )


            # -------------------------------------------------
            # SAVE FACE WIDTH FOR CALIBRATION
            # -------------------------------------------------

            last_face_width = (
                primary_face["w"]
            )


            # -------------------------------------------------
            # RAW DISTANCE
            # -------------------------------------------------

            raw_distance = (
                primary_face["distance"]
            )


            # -------------------------------------------------
            # EMA SMOOTHING
            # -------------------------------------------------

            if previous_distance is None:

                previous_distance = (
                    raw_distance
                )


            smoothed_distance = (
                ALPHA
                * raw_distance
                +
                (1 - ALPHA)
                * previous_distance
            )


            previous_distance = (
                smoothed_distance
            )


            primary_face[
                "distance"
            ] = smoothed_distance


            # -------------------------------------------------
            # DRAW ALL FACES
            # -------------------------------------------------

            for index, face in enumerate(
                faces
            ):

                x = face["x"]

                y = face["y"]

                w = face["w"]

                h = face["h"]


                face_center_x = int(
                    face["center_x"]
                )

                face_center_y = int(
                    face["center_y"]
                )


                # -------------------------------------------------
                # FACE BOX THICKNESS
                # -------------------------------------------------

                if index == 0:

                    thickness = 3

                else:

                    thickness = 2


                # -------------------------------------------------
                # DRAW FACE RECTANGLE
                # -------------------------------------------------

                cv2.rectangle(
                    frame,
                    (
                        x,
                        y
                    ),
                    (
                        x + w,
                        y + h
                    ),
                    (0, 255, 0),
                    thickness
                )


                # -------------------------------------------------
                # DRAW SIMPLE CENTER DOT
                # -------------------------------------------------

                cv2.circle(
                    frame,
                    (
                        face_center_x,
                        face_center_y
                    ),
                    5,
                    (0, 0, 255),
                    -1
                )


                # -------------------------------------------------
                # LABEL
                # -------------------------------------------------

                label = (
                    f"Face {index + 1} | "
                    f"Z: "
                    f"{face['distance']:.2f}m | "
                    f"Angle: "
                    f"{face['angle']:.1f}deg"
                )


                cv2.putText(
                    frame,
                    label,
                    (
                        x,
                        max(
                            y - 10,
                            20
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )


        else:

            # -------------------------------------------------
            # NO FACE DETECTED
            # -------------------------------------------------

            last_face_width = None

            previous_distance = None


            cv2.putText(
                frame,
                "No Face Detected",
                (
                    20,
                    40
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


        # =================================================
        # FPS
        # =================================================

        current_time = (
            time.time()
        )


        elapsed = (
            current_time
            - previous_time
        )


        if elapsed > 0:

            fps = (
                1
                / elapsed
            )

        else:

            fps = 0


        previous_time = (
            current_time
        )


        # =================================================
        # DISPLAY FPS
        # =================================================

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (
                20,
                75
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # =================================================
        # DISPLAY FOCAL LENGTH
        # =================================================

        cv2.putText(
            frame,
            f"Focal Length: "
            f"{focal_length:.1f}px",
            (
                20,
                frame_height - 45
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )


        # =================================================
        # DISPLAY FACE COUNT
        # =================================================

        cv2.putText(
            frame,
            f"Faces: "
            f"{len(faces)}",
            (
                20,
                frame_height - 15
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )


        # =================================================
        # SHOW CAMERA
        # =================================================

        cv2.imshow(
            "Face Distance + Angle Estimator",
            frame
        )


        # =================================================
        # KEYBOARD
        # =================================================

        key = (
            cv2.waitKey(1)
            & 0xFF
        )


        # -------------------------------------------------
        # QUIT
        # -------------------------------------------------

        if key == ord("q"):

            break


        # -------------------------------------------------
        # CALIBRATE
        # -------------------------------------------------

        elif key == ord("c"):

            if (
                last_face_width
                is not None
            ):

                focal_length = (
                    calculate_focal_length(
                        CALIBRATION_DISTANCE,
                        REAL_FACE_WIDTH,
                        last_face_width
                    )
                )


                previous_distance = None


                print(
                    "\n[CALIBRATED]"
                )


                print(
                    f"Face width: "
                    f"{last_face_width}px"
                )


                print(
                    f"Focal length: "
                    f"{focal_length:.2f}px"
                )


                print(
                    "Press S to save."
                )


            else:

                print(
                    "[WARNING] "
                    "No face detected."
                )


        # -------------------------------------------------
        # SAVE
        # -------------------------------------------------

        elif key == ord("s"):

            save_focal_length(
                focal_length
            )


        # -------------------------------------------------
        # RESET
        # -------------------------------------------------

        elif key == ord("r"):

            focal_length = (
                DEFAULT_FOCAL_LENGTH
            )


            previous_distance = None


            print(
                "[RESET] "
                "Focal length reset."
            )


    # =====================================================
    # CLEANUP
    # =====================================================

    cap.release()

    cv2.destroyAllWindows()

    detector.close()


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    main()
