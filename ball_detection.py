import cv2
import numpy as np
import time


# ============================================================
# RED BALL DETECTION SYSTEM
# Color + Shape Based Detection
# ============================================================

# ============================================================
# RED COLOR HSV RANGES
# ============================================================
# In OpenCV HSV, red is located at both ends of the hue range.
#
# Red Range 1: H = 0 to 10
# Red Range 2: H = 170 to 179

LOWER_RED_1 = np.array([0, 100, 100])
UPPER_RED_1 = np.array([10, 255, 255])

LOWER_RED_2 = np.array([170, 100, 100])
UPPER_RED_2 = np.array([179, 255, 255])


# ============================================================
# DETECTION SETTINGS
# ============================================================

# Ignore balls smaller than this radius
MIN_RADIUS = 8

# Minimum circularity
# 1.0 = perfect circle
MIN_CIRCULARITY = 0.7


# ============================================================
# TRACKBAR FUNCTION
# ============================================================

def nothing(x):
    pass


# ============================================================
# CREATE HSV TRACKBARS
# ============================================================

def create_trackbars():

    cv2.namedWindow("Tune Red")

    # --------------------------------------------------------
    # RED RANGE 1
    # --------------------------------------------------------

    cv2.createTrackbar(
        "H1 Min",
        "Tune Red",
        0,
        179,
        nothing
    )

    cv2.createTrackbar(
        "H1 Max",
        "Tune Red",
        10,
        179,
        nothing
    )

    # --------------------------------------------------------
    # RED RANGE 2
    # --------------------------------------------------------

    cv2.createTrackbar(
        "H2 Min",
        "Tune Red",
        170,
        179,
        nothing
    )

    cv2.createTrackbar(
        "H2 Max",
        "Tune Red",
        179,
        179,
        nothing
    )

    # --------------------------------------------------------
    # SATURATION
    # --------------------------------------------------------

    cv2.createTrackbar(
        "S Min",
        "Tune Red",
        100,
        255,
        nothing
    )

    cv2.createTrackbar(
        "S Max",
        "Tune Red",
        255,
        255,
        nothing
    )

    # --------------------------------------------------------
    # VALUE
    # --------------------------------------------------------

    cv2.createTrackbar(
        "V Min",
        "Tune Red",
        100,
        255,
        nothing
    )

    cv2.createTrackbar(
        "V Max",
        "Tune Red",
        255,
        255,
        nothing
    )


# ============================================================
# READ HSV TRACKBAR VALUES
# ============================================================

def read_trackbars():

    h1_min = cv2.getTrackbarPos(
        "H1 Min",
        "Tune Red"
    )

    h1_max = cv2.getTrackbarPos(
        "H1 Max",
        "Tune Red"
    )

    h2_min = cv2.getTrackbarPos(
        "H2 Min",
        "Tune Red"
    )

    h2_max = cv2.getTrackbarPos(
        "H2 Max",
        "Tune Red"
    )

    s_min = cv2.getTrackbarPos(
        "S Min",
        "Tune Red"
    )

    s_max = cv2.getTrackbarPos(
        "S Max",
        "Tune Red"
    )

    v_min = cv2.getTrackbarPos(
        "V Min",
        "Tune Red"
    )

    v_max = cv2.getTrackbarPos(
        "V Max",
        "Tune Red"
    )

    # First red HSV range
    lower_red_1 = np.array(
        [h1_min, s_min, v_min],
        dtype=np.uint8
    )

    upper_red_1 = np.array(
        [h1_max, s_max, v_max],
        dtype=np.uint8
    )

    # Second red HSV range
    lower_red_2 = np.array(
        [h2_min, s_min, v_min],
        dtype=np.uint8
    )

    upper_red_2 = np.array(
        [h2_max, s_max, v_max],
        dtype=np.uint8
    )

    return (
        lower_red_1,
        upper_red_1,
        lower_red_2,
        upper_red_2
    )


# ============================================================
# RED BALL DETECTION FUNCTION
# ============================================================

def detect_ball(
    frame,
    lower_red_1,
    upper_red_1,
    lower_red_2,
    upper_red_2
):

    """
    Detects the best red ball in the camera frame.

    Returns:
        best_ball = (x, y, radius)
        mask = red color mask

    If no ball is detected:
        best_ball = None
    """

    # --------------------------------------------------------
    # STEP 1: Convert BGR image to HSV
    # --------------------------------------------------------

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # --------------------------------------------------------
    # STEP 2: Create first red mask
    # --------------------------------------------------------

    mask1 = cv2.inRange(
        hsv,
        lower_red_1,
        upper_red_1
    )

    # --------------------------------------------------------
    # STEP 3: Create second red mask
    # --------------------------------------------------------

    mask2 = cv2.inRange(
        hsv,
        lower_red_2,
        upper_red_2
    )

    # --------------------------------------------------------
    # STEP 4: Combine both red masks
    # --------------------------------------------------------

    mask = cv2.bitwise_or(
        mask1,
        mask2
    )

    # --------------------------------------------------------
    # STEP 5: Remove small noise
    # --------------------------------------------------------

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # --------------------------------------------------------
    # STEP 6: Fill small gaps
    # --------------------------------------------------------

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # --------------------------------------------------------
    # STEP 7: Find contours
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # No ball detected yet
    best_ball = None

    # Best detection score
    best_score = 0

    # --------------------------------------------------------
    # STEP 8: Analyze each contour
    # --------------------------------------------------------

    for contour in contours:

        # Calculate contour area
        area = cv2.contourArea(
            contour
        )

        # Ignore very small objects
        if area < 50:
            continue

        # Calculate contour perimeter
        perimeter = cv2.arcLength(
            contour,
            True
        )

        # Avoid division by zero
        if perimeter == 0:
            continue

        # ----------------------------------------------------
        # Calculate circularity
        # ----------------------------------------------------

        circularity = (
            4 * np.pi * area
            / (perimeter * perimeter)
        )

        # Ignore non-circular objects
        if circularity < MIN_CIRCULARITY:
            continue

        # ----------------------------------------------------
        # Find minimum enclosing circle
        # ----------------------------------------------------

        (x, y), radius = cv2.minEnclosingCircle(
            contour
        )

        # Ignore objects that are too small
        if radius < MIN_RADIUS:
            continue

        # ----------------------------------------------------
        # Calculate detection score
        # ----------------------------------------------------

        score = area * circularity

        # ----------------------------------------------------
        # Select the best red ball
        # ----------------------------------------------------

        if score > best_score:

            best_score = score

            best_ball = (
                int(x),
                int(y),
                int(radius)
            )

    return best_ball, mask


# ============================================================
# FPS COUNTER
# ============================================================

class FPSCounter:

    def __init__(self):

        self.prev_time = time.time()

        self.fps = 0.0

    def update(self):

        current_time = time.time()

        elapsed = (
            current_time
            - self.prev_time
        )

        self.prev_time = current_time

        if elapsed > 0:

            self.fps = (
                1.0
                / elapsed
            )

        return self.fps


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # Open default webcam
    # --------------------------------------------------------

    cap = cv2.VideoCapture(0)

    # Check webcam
    if not cap.isOpened():

        print()
        print("ERROR: Could not open webcam.")
        print("Please check your camera connection.")
        print()

        return

    # --------------------------------------------------------
    # Create FPS counter
    # --------------------------------------------------------

    fps_counter = FPSCounter()

    # --------------------------------------------------------
    # Color tuning mode
    # --------------------------------------------------------

    tuning_mode = False

    # --------------------------------------------------------
    # Copy default red HSV ranges
    # --------------------------------------------------------

    lower_red_1 = LOWER_RED_1.copy()
    upper_red_1 = UPPER_RED_1.copy()

    lower_red_2 = LOWER_RED_2.copy()
    upper_red_2 = UPPER_RED_2.copy()

    # --------------------------------------------------------
    # Print instructions
    # --------------------------------------------------------

    print()
    print("==========================================")
    print("       RED BALL DETECTION SYSTEM")
    print("==========================================")
    print()
    print("Target Color : RED")
    print()
    print("CONTROLS:")
    print("  T = Toggle HSV color tuning")
    print("  Q = Quit")
    print()
    print("Default HSV ranges:")
    print("  Red Range 1 : H 0 - 10")
    print("  Red Range 2 : H 170 - 179")
    print()
    print("==========================================")
    print()

    # ========================================================
    # MAIN CAMERA LOOP
    # ========================================================

    while True:

        # ----------------------------------------------------
        # Read webcam frame
        # ----------------------------------------------------

        ret, frame = cap.read()

        # Check frame
        if not ret:

            print(
                "ERROR: Could not read webcam frame."
            )

            break

        # ----------------------------------------------------
        # Flip frame horizontally
        # Creates mirror-like camera view
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )

        # ----------------------------------------------------
        # Read tuning values
        # ----------------------------------------------------

        if tuning_mode:

            (
                lower_red_1,
                upper_red_1,
                lower_red_2,
                upper_red_2
            ) = read_trackbars()

        # ----------------------------------------------------
        # Detect red ball
        # ----------------------------------------------------

        ball, mask = detect_ball(
            frame,
            lower_red_1,
            upper_red_1,
            lower_red_2,
            upper_red_2
        )

        # ====================================================
        # IF RED BALL IS DETECTED
        # ====================================================

        if ball is not None:

            x, y, radius = ball

            # ------------------------------------------------
            # Draw green circle around red ball
            # ------------------------------------------------

            cv2.circle(
                frame,
                (x, y),
                radius,
                (0, 255, 0),
                3
            )

            # ------------------------------------------------
            # Draw center point
            # ------------------------------------------------

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 0, 255),
                -1
            )

            # ------------------------------------------------
            # Display detection text
            # ------------------------------------------------

            text = (
                f"RED BALL DETECTED | "
                f"X: {x} | "
                f"Y: {y} | "
                f"Radius: {radius}px"
            )

            cv2.putText(
                frame,
                text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # ====================================================
        # IF RED BALL IS NOT DETECTED
        # ====================================================

        else:

            cv2.putText(
                frame,
                "NO RED BALL DETECTED",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ----------------------------------------------------
        # Calculate FPS
        # ----------------------------------------------------

        fps = fps_counter.update()

        # ----------------------------------------------------
        # Display FPS
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # ----------------------------------------------------
        # Display main camera window
        # ----------------------------------------------------

        cv2.imshow(
            "Red Ball Detection",
            frame
        )

        # ----------------------------------------------------
        # Display red mask when tuning
        # ----------------------------------------------------

        if tuning_mode:

            cv2.imshow(
                "Red Mask",
                mask
            )

        # ----------------------------------------------------
        # Read keyboard input
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        # ----------------------------------------------------
        # Press Q to quit
        # ----------------------------------------------------

        if key == ord("q"):

            break

        # ----------------------------------------------------
        # Press T to toggle tuning mode
        # ----------------------------------------------------

        elif key == ord("t"):

            tuning_mode = not tuning_mode

            if tuning_mode:

                create_trackbars()

            else:

                cv2.destroyWindow(
                    "Tune Red"
                )

                cv2.destroyWindow(
                    "Red Mask"
                )

    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()

    cv2.destroyAllWindows()


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()