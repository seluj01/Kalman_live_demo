import cv2
import numpy as np

def nothing(x):
    pass

# Initialize webcam
cap = cv2.VideoCapture(0)

# Create a window for sliders
cv2.namedWindow('HSV Sliders')
cv2.resizeWindow('HSV Sliders', 400, 300)

# Create sliders for HSV range
cv2.createTrackbar('H_min', 'HSV Sliders', 20, 179, nothing)
cv2.createTrackbar('H_max', 'HSV Sliders', 30, 179, nothing)
cv2.createTrackbar('S_min', 'HSV Sliders', 100, 255, nothing)
cv2.createTrackbar('S_max', 'HSV Sliders', 255, 255, nothing)
cv2.createTrackbar('V_min', 'HSV Sliders', 100, 255, nothing)
cv2.createTrackbar('V_max', 'HSV Sliders', 255, 255, nothing)

while True:
    # Read frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Get slider values
    h_min = cv2.getTrackbarPos('H_min', 'HSV Sliders')
    h_max = cv2.getTrackbarPos('H_max', 'HSV Sliders')
    s_min = cv2.getTrackbarPos('S_min', 'HSV Sliders')
    s_max = cv2.getTrackbarPos('S_max', 'HSV Sliders')
    v_min = cv2.getTrackbarPos('V_min', 'HSV Sliders')
    v_max = cv2.getTrackbarPos('V_max', 'HSV Sliders')

    # Define HSV range for yellow
    lower_yellow = np.array([h_min, s_min, v_min])
    upper_yellow = np.array([h_max, s_max, v_max])

    # Create a mask for yellow
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Draw contours on the original frame
    for contour in contours:
        # Filter small contours (noise)
        if cv2.contourArea(contour) > 500:
            # Get the center of the contour
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                # Draw a circle at the center
                cv2.circle(frame, (cX, cY), 5, (0, 255, 0), -1)
                # Draw the contour
                cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

    # Display the input and mask
    cv2.imshow('Input', frame)
    cv2.imshow('Mask', mask)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
