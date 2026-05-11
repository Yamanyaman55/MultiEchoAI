import cv2
import numpy as np
import tempfile
import os
import matplotlib.pyplot as plt

def process_video_motion(video_path):
    """
    Processes a video to detect motion anomalies using Optical Flow.
    Returns:
        processed_video_path (str): Path to the processed video.
        avg_motion_score (float): A scalar representing average motion intensity.
    """
    
    cap = cv2.VideoCapture(video_path)
    
    # Read first frame
    ret, prev_frame = cap.read()
    if not ret:
        return None, 0.0

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    
    # Setup output video
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    output_path = os.path.join(tempfile.gettempdir(), "processed_echo.mp4")
    
    # Try H.264 (avc1) first, which is better for browsers (especially on Mac), then mp4v
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    except:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Feature extraction variables
    # 3x3 Grid features
    grid_motion = np.zeros((3, 3))
    total_motion = 0 
    frame_count = 0
    last_frame_rgb = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate Optical Flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # Calculate magnitude
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Grid Analysis
        h, w = magnitude.shape
        h_step = h // 3
        w_step = w // 3
        
        current_grid_features = []
        for r in range(3):
            for c in range(3):
                # Define roi
                y1 = r * h_step
                y2 = (r + 1) * h_step
                x1 = c * w_step
                x2 = (c + 1) * w_step
                
                # Mean motion in this cell
                cell_mean = np.mean(magnitude[y1:y2, x1:x2])
                grid_motion[r, c] += cell_mean
        
        # Visualize flow
        mask = np.zeros_like(frame)
        mask[..., 1] = 255 # Saturation
        mask[..., 0] = angle * 180 / np.pi / 2 # Hue
        norm_mag = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        mask[..., 2] = norm_mag # Value
        
        rgb_flow = cv2.cvtColor(mask, cv2.COLOR_HSV2BGR)
        
        # Blend original frame with flow
        blended = cv2.addWeighted(frame, 0.7, rgb_flow, 0.3, 0)
        
        # Draw Grid Lines for visualization
        for i in range(1, 3):
            cv2.line(blended, (i * w_step, 0), (i * w_step, h), (0, 255, 0), 1)
            cv2.line(blended, (0, i * h_step), (w, i * h_step), (0, 255, 0), 1)

        if not out.isOpened():
             # Fallback if avc1 failed to open
             fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
             out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        out.write(blended)
        
        last_frame_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB) # Store for static display
        
        total_motion += np.mean(magnitude)
        frame_count += 1
        
        prev_gray = gray

    cap.release()
    out.release()
    
    avg_motion = total_motion / frame_count if frame_count > 0 else 0
    
    # Finalize Grid Features -> 9-dim vector + global avg = 10-dim
    if frame_count > 0:
        grid_motion /= frame_count
        
    feature_vector = grid_motion.flatten().tolist()
    feature_vector.append(float(avg_motion)) # Add global average as 10th feature
    
    
    return output_path, avg_motion, last_frame_rgb, feature_vector

def create_bullseye_plot(feature_vector):
    """
    Creates an AHA-style Bullseye (Polar) plot from the 9-region feature vector.
    Maps 3x3 grid to a polar coordinate system:
    - Inner Circle (Apical): Center region of grid
    - Middle Ring (Mid): Middle 4 regions of grid
    - Outer Ring (Basal): Corner 4 regions of grid
    (This is a simplified mapping for visual effect)
    """
    # Extract grid features (first 9)
    grid_feats = np.array(feature_vector[:9])
    
    # 3x3 Grid Indices:
    # 0 1 2
    # 3 4 5
    # 6 7 8
    
    # Mapping Strategy:
    # Center (4) -> Apex (Inner)
    # Cross (1, 3, 5, 7) -> Mid
    # Corners (0, 2, 6, 8) -> Basal (Outer)
    
    apex_val = grid_feats[4]
    mid_vals = [grid_feats[1], grid_feats[5], grid_feats[7], grid_feats[3]] # Clockwise
    basal_vals = [grid_feats[2], grid_feats[8], grid_feats[6], grid_feats[0]] # Clockwise
    
    # Setup Polar Plot
    theta_mid = np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
    theta_basal = np.linspace(0.0, 2 * np.pi, 4, endpoint=False) + (np.pi/4) # Offset for visual variance
    
    # Plotting
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection='polar')
    
    # Color mapping (Motion -> Color)
    # Low Motion (Risk) -> Red/Dark, High Motion (Normal) -> Blue/Bright
    # We use a custom colormap or normalize to 'coolwarm'
    norm = plt.Normalize(0, 3.5) # Assuming motion range 0-3.5
    cmap = plt.cm.RdYlBu
    
    # 1. Apex (Center Circle)
    # Simulate circle with wide bars
    ax.bar(0, 1, width=2*np.pi, color=cmap(norm(apex_val)), edgecolor='white', linewidth=2)
    
    # 2. Mid Ring (Radius 1 to 2)
    ax.bar(theta_mid, 1, width=np.pi/2, bottom=1, color=[cmap(norm(v)) for v in mid_vals], edgecolor='white', linewidth=2)
    
    # 3. Basal Ring (Radius 2 to 3)
    ax.bar(theta_basal, 1, width=np.pi/2, bottom=2, color=[cmap(norm(v)) for v in basal_vals], edgecolor='white', linewidth=2)
    
    # Styling
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.grid(False)
    ax.spines['polar'].set_visible(False)
    plt.title("Kalp Duvarı Hareket Haritası\n(AHA Bullseye View)", color='black', fontsize=12)
    
    # Add colorbar for reference
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7, pad=0.1)
    cbar.set_label('Hareket Miktarı (Mavi=İyi, Kırmızı=Risk)', fontsize=8)
    
    return fig
