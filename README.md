# Kalman_live_demo
Tracking of a colored ball in webcam image using OpenCV and a Kalman filter, implemented in Python. Covariances and rates can be adjusted in real-time to discuss their effects. Used for introducing students to the Kalman filter.  
It tracks a yellow ball by default, but the HSV color mask can be adjusted easily in `adjust_hsv_range.py`.

![screenshot with Tracking of yellow ball, and adjutable trackbars](screenshot.png)

- Measurement mean and covariance (1-sigma ellipse) in red
- Filtered position mean and covariance (1-sigma ellipse) in green
- Filtered velocity mean and covariance (1-sigma ellipse of arrow tip) in blue


#### Requirements
Python, NumPy, OpenCV

