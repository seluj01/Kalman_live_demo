import cv2
import numpy as np
import time
import warnings

# draw covariance ellipse on x-y
def draw_cov(img, cov_matrix, mu, color=(0, 0, 0), thickness=2):
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    axis_lengths = np.sqrt(eigenvalues)
    angle = np.degrees(np.arctan2(eigenvectors[1,0], eigenvectors[0,0])) # ang of first eigenvector
    # Draw the ellipse
    cv2.ellipse(img, center=(int(mu[0]), int(mu[1])),
        axes=(int(axis_lengths[0]), int(axis_lengths[1])), angle=int(angle),
        startAngle=0, endAngle=360,
        color=color, thickness=thickness)

# Trackbar callbacks
def nothing(x):
    pass

# Main function
def main():

    # get webcam image and create window
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    cv2.namedWindow("Tracking",cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("Tracking", 800, 600)
    cv2.createTrackbar("Process noise (p) std (pixel)", "Tracking", 5, 100, nothing)
    cv2.createTrackbar("Process noise (v) std (pixel)", "Tracking", 15, 100, nothing)
    cv2.createTrackbar("Measurement noise std (pixel)", "Tracking", 10, 100, nothing)
    cv2.createTrackbar("Measurement timestep (ms)    ", "Tracking", 1000, 5000, nothing)
    cv2.createTrackbar("Kalman timestep (ms)         ", "Tracking", 10, 1000, nothing)




    last_successful_measurement_time = -100.0
    current_iteration_time = 0.0

    # Kalman filter init
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], np.float64)
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], np.float64)
    
    x0 = np.array([300, 250, 0, 0], dtype=np.float64)
    P0 = np.diag(np.array([10**2, 10**2, 1**2, 1**2], dtype=np.float64))
    x = x0
    P = P0

    while True:
        ret, img = cap.read()
        if not ret:
            break
        current_iteration_time = time.time()
        # Get slider values
        process_noise_p_std   = cv2.getTrackbarPos("Process noise (p) std (pixel)", "Tracking")
        process_noise_v_std   = cv2.getTrackbarPos("Process noise (v) std (pixel)", "Tracking")
        measurement_noise_std = cv2.getTrackbarPos("Measurement noise std (pixel)", "Tracking")
        measurement_timestep  = cv2.getTrackbarPos("Measurement timestep (ms)    ", "Tracking") / 1000.0
        dt                    = cv2.getTrackbarPos("Kalman timestep (ms)         ", "Tracking") / 1000.0


        # OpenCV image processing to get ball position
        successful_measurement = False
        if (current_iteration_time - last_successful_measurement_time) >= measurement_timestep:
            # extract yellow color and ball position
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lower_yellow = np.array([20, 100, 100])
            upper_yellow = np.array([30, 255, 255])
            mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                successful_measurement = True
                last_successful_measurement_time = current_iteration_time
                largest_contour = max(contours, key=cv2.contourArea)
                y, _ = cv2.minEnclosingCircle(largest_contour)

        ball_in_image = current_iteration_time - last_successful_measurement_time <= measurement_timestep + dt
        print(f"{current_iteration_time - last_successful_measurement_time=}")
        print(f"{measurement_timestep + dt=}")
        print(f"{ball_in_image=}")


        # Kalman filter if ball is in image
        if ball_in_image:

            # Covariance matrices
            Q = np.array([[process_noise_p_std**2, 0, 0, 0],
                         [0, process_noise_p_std**2, 0, 0],
                         [0, 0, process_noise_v_std**2, 0], 
                         [0, 0, 0, process_noise_v_std**2]], np.float64)
            R = np.eye(2, dtype=np.float64) * measurement_noise_std**2

            # Discrete model
            Ad = np.eye(4, dtype=np.float64) + dt*A
            

            # Prediction
            xpred = Ad @ x
            Ppred = Ad @ P @ Ad.T + Q


            # Update (if new measurement)
            if successful_measurement:
                ypred = H @ xpred
                S = H @ Ppred @ H.T + R
                K = Ppred @ H.T @ np.linalg.inv(S)
                x = xpred + K @ (y - ypred)
                P = (np.eye(4, dtype=np.float64) - K @ H) @ Ppred
            else:
                x = xpred
                P = Ppred


        else:
            # no ball detected, back to init (x0, P0)
            x = x0
            P = P0
        
        
        # Draw (colors in OpenCV are BGR, not RGB)
        x_int = (int(x[0]), int(x[1]), int(x[2]), int(x[3]))
        if ball_in_image:
            # measure
            draw_cov(img, R, y, color=(0, 0, 255)) # red
            cv2.drawMarker(img, (int(y[0]), int(y[1])), color=(0, 0, 255))

        # filtered state
        draw_cov(img, P[0:2,0:2], x[0:2], color=(0, 255, 0)) # green
        cv2.drawMarker(img, x_int[0:2], color=(0, 255, 0))
        # velocity
        draw_cov(img, P[2:4,2:4], x[0:2]+x[2:4], color=(255, 100, 0))
        cv2.arrowedLine(img, x_int[0:2], np.add(x_int[0:2],x_int[2:4]), color=(255, 100, 0), thickness=2)
        v = np.sqrt(x[2]**2 + x[3]**2)
        sigma_v = np.sqrt(P[2,2] + P[3,3])
        cv2.putText(img, f"{v:.2f} +/- {sigma_v:.2f}", (int(x0[0]+0.5*x[2]), int(x[1]+0.5*x[3])),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,100,0),2)
        cv2.imshow("Tracking", img)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Stall loop to maintain desired_timestep
        current_iteration_computation_time = time.time() - current_iteration_time
        time_to_sleep = dt - current_iteration_computation_time
        time.sleep(max(0, time_to_sleep)) # Never sleep for negative time
        if time_to_sleep<=0:
            warnings.warn("Computation time per iteration > time allowed per iteration !")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
