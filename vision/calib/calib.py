import cv2 as cv
import glob
import json
import numpy as np
import sys

# ==========================================
# CHARUCO BOARD CONFIGURATION
# ==========================================
# Define the layout of your physical board.
# Note: These are SQUARE counts (columns, rows), not inner corners!
SQUARES_X = 10
SQUARES_Y = 8
SQUARE_LENGTH = 0.04  # Size of a square side (e.g., 0.04 meters / 40mm)
MARKER_LENGTH = 0.02  # Size of an inner ArUco marker side (e.g., 0.02 meters / 20mm)

# Initialize ArUco Dictionary and ChArUco Board setup
ARUCO_DICT = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
BOARD = cv.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, ARUCO_DICT
)
DETECTOR = cv.aruco.CharucoDetector(BOARD)


def show(img, time=0):
    cv.namedWindow("image", cv.WINDOW_NORMAL)
    cv.resizeWindow("image", 640, 480)
    cv.imshow("image", img)
    cv.waitKey(time)


def calibrateHomography(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Detect ChArUco board layout
    charuco_corners, charuco_ids, _, _ = DETECTOR.detectBoard(gray)

    if charuco_corners is not None and len(charuco_corners) >= 4:
        # 1. Get the true, flat 3D coordinates of ALL corners on this specific board setup
        all_ideal_corners = BOARD.getChessboardCorners()

        # 2. Extract the ideal 3D positions only for the corners we actually detected
        detected_ideal_corners = all_ideal_corners[charuco_ids.flatten()]

        # 3. Drop the Z-axis (since it's flat 2D) and scale to output pixel dimensions
        # Adjust the scaling factor (e.g., 25000) and offset to size your output canvas
        points_target = detected_ideal_corners[:, :2] * 20000 + [100, 100]

        # 4. Compute the transformation matrix mapping current perspective to top-down view
        homography, status = cv.findHomography(charuco_corners, points_target)

        # Draw the detected markers for visual validation
        cv.aruco.drawDetectedCornersCharuco(img, charuco_corners, charuco_ids)
        show(img)

        return homography
    else:
        print("Error: Could not find enough ChArUco corners for Homography!")
        return None


# ==========================================
# PHASE 1: MULTI-IMAGE CAMERA CALIBRATION
# ==========================================
all_charuco_corners = []
all_charuco_ids = []
image_shape = None

images = glob.glob("./calib_img/image*.jpg")
if not images:
    print("No calibration images found! Check your file path string matching.")
    sys.exit()

for fname in images:
    img = cv.imread(fname)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    if image_shape is None:
        image_shape = gray.shape[::-1]

    # Detect markers and interpolate chessboard intersections
    charuco_corners, charuco_ids, _, _ = DETECTOR.detectBoard(gray)

    # ChArUco requires a bare minimum of 4 points to process, though more yields better calibration
    if charuco_corners is not None and len(charuco_corners) >= 4:
        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)

        # Draw details on image frame and display
        cv.aruco.drawDetectedCornersCharuco(img, charuco_corners, charuco_ids)
        show(img, 100)
    else:
        print(f"Rejected (insufficient corners found): {fname}")

cv.destroyAllWindows()

if len(all_charuco_corners) == 0:
    print("Error: No images had enough valid ChArUco corners detected.")
    sys.exit()

# Calibrate camera matrices using specific ChArUco engine optimization
ret, mtx, dist, rvecs, tvecs = cv.aruco.calibrateCameraCharuco(
    charucoCorners=all_charuco_corners,
    charucoIds=all_charuco_ids,
    board=BOARD,
    imageSize=image_shape,
    cameraMatrix=None,
    distCoeffs=None,
)

# ==========================================
# PHASE 2: UNDISTORT & PERSPECTIVE WARP
# ==========================================
img = cv.imread("./calib_img/target.jpg")
if img is None:
    print("Error: 'target.jpg' image file not found.")
    sys.exit()

h, w = img.shape[:2]
newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

# Physical camera lens distortion removal
img_undistorted = cv.undistort(img, mtx, dist, None, newcameramtx)
show(img_undistorted)

# Geometric viewpoint warping
h_matrix = calibrateHomography(img_undistorted)

if h_matrix is not None:
    img_warped = cv.warpPerspective(img_undistorted, h_matrix, (1400, 1000))
    show(img_warped)

    # Save calculated lens profile details to JSON output string
    output_data = {
        "m": mtx.tolist(),
        "d": dist.tolist(),
        "h": h_matrix.tolist(),
    }
    json.dump(output_data, sys.stdout)
    print()