#!/usr/bin/python -Bu

import sys
import time
import cv2 as cv
import numpy as np

# ==========================================
# 1. INJECTED CALIBRATION DATA (Basler Specs)
# ==========================================
conf = {
    "m": [[2100.8580028405177, 0.0, 322.7617301119996], [0.0, 2698.86736448185, 238.45745375773814], [0.0, 0.0, 1.0]],
    "d": [[-0.6657577787436624, 3.3498148806153676, -0.004508554007855143, -0.0038264231256929944, -0.03126766570608244]],
    "h": [[21.446685188069956, 1.2607853939086346, -2278.2099047538604], [-1.088073249101486, 21.62110060980973, -2140.023841684742], [-1.8629197257744346e-05, 4.61647873609661e-05, 1.0]]
}

m = np.array(conf['m'])
d = np.array(conf['d'])
h = np.array(conf['h'])

# ==========================================
# 2. LOCAL WEBCAM INITIALIZATION
# ==========================================
W, H = 640, 480
cap = cv.VideoCapture(0, cv.CAP_DSHOW)
cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, H)

if not cap.isOpened():
    print("Error: Standard USB webcam could not be opened.")
    sys.exit()

print("Webcam initialized successfully at 640x480.")

# Pre-computed acceleration maps
n, _ = cv.getOptimalNewCameraMatrix(m, d, (W, H), 1, (W, H))
MAP_X, MAP_Y = cv.initUndistortRectifyMap(m, d, None, n, (W, H), cv.CV_32FC1)

colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

def process_frame(img, view_mode):
    """
    view_mode 0: Raw Webcam Feed
    view_mode 1: Undistorted & Warped Perspective
    """
    if view_mode == 0:
        return img
        
    img_rectified = cv.remap(img, MAP_X, MAP_Y, cv.INTER_LINEAR)
    img_warped = cv.warpPerspective(img_rectified, h, (1400, 1000))
    return img_warped

def findItems(img, trigger=0):
    items = []
    if img is None:
        return items
        
    # Step 1: Smooth out the high-frequency grid noise from the mesh mat
    blurred = cv.GaussianBlur(img, (11, 11), 0)
    
    # Step 2: Convert to HSV space
    hsv = cv.cvtColor(blurred, cv.COLOR_BGR2HSV)
    
    # Step 3: Track RED (Handles spectral wrapping)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv.bitwise_or(mask1, mask2)
    
    # Step 4: Morphological Closing & Opening to seal text gaps on packaging
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (15, 15))
    cleaned_mask = cv.morphologyEx(red_mask, cv.MORPH_CLOSE, kernel)
    cleaned_mask = cv.morphologyEx(cleaned_mask, cv.MORPH_OPEN, kernel)
    
    # Step 5: Find contours on the cleaned color mask
    contours, _ = cv.findContours(cleaned_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv.contourArea(cnt)
        
        # Filter out anything smaller than a standard package box
        if area < 8000:
            continue
            
        print(f"Target Box Detected! Area: {area}")
        
        # Draw a clean green outline around the validated target
        cv.drawContours(img, [cnt], -1, (0, 255, 0), 3)
        
        # Compute central tracking point
        (x, y), r = cv.minEnclosingCircle(cnt)
        cv.circle(img, (int(x), int(y)), 10, (0, 0, 255), -1)
        
        # Structured exactly like your production robot script expects
        items.append({
            'pos': {
                'x': trigger - x / 10,
                'y': y / 10,
                'z': -25,
                'r': 0
            },
            'color': 0, 
            'area': area
        })
        
    items.sort(key=lambda e: e['pos']['x'])
    return items

# ==========================================
# 3. MAIN RUNTIME EXECUTION LOOP
# ==========================================
if __name__ == "__main__":
    win_name = 'Local Object Tracking Feed'
    cv.namedWindow(win_name, cv.WINDOW_NORMAL)
    cv.resizeWindow(win_name, 900, 650)
    
    view_mode = 0  # Starts in RAW mode so you can position your layout
    is_fullscreen = False
    
    print("\n--- Interactive Diagnostics Mode ---")
    print(" Press [v] to switch views (Current: RAW WEBCAM FEED)")
    print(" Press [f] to toggle FULLSCREEN window display")
    print(" Press [q] or Esc to exit application\n")
    
    try:
        while True:
            cap.grab()
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
                
            # Process view state
            display_img = process_frame(frame, view_mode)
            
            # Run tracking logic
            items = findItems(display_img, trigger=0)
            
            # FIXED: Corrected dict navigation path to prevent KeyError
            for item in items:
                pos = item['pos']
                print(f"Item Found -> X: {pos['x']:.2f} Y: {pos['y']:.2f} | Area: {item['area']}")
            
            # Visual status display overlay
            mode_text = "RAW WEBCAM (Testing)" if view_mode == 0 else "WARPED PERSPECTIVE"
            cv.putText(display_img, f"Mode: {mode_text} | 'v'=Swap View | 'f'=Fullscreen", 
                       (20, 40), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv.imshow(win_name, display_img)
            
            # Capture keyboard commands
            key = cv.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('v'):
                view_mode = 1 if view_mode == 0 else 0
                print(f"Swapped view mode to: {'Warped' if view_mode == 1 else 'Raw'}")
            elif key == ord('f'):
                is_fullscreen = not is_fullscreen
                if is_fullscreen:
                    cv.setWindowProperty(win_name, cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)
                else:
                    cv.setWindowProperty(win_name, cv.WND_PROP_FULLSCREEN, cv.WINDOW_NORMAL)
                    cv.resizeWindow(win_name, 900, 650)

    finally:
        cap.release()
        cv.destroyAllWindows()