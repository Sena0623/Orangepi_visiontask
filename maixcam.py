
from maix import app, display, image,time
import cv2
import numpy as np

cam = camera.Camera(320, 240, image.Format.FMT_BGR888)
disp = display.Display()
while not app.need_exit():
    t0 =time.ticks_ms()
    frame = cam.read()
    original = image.image2cv(frame, ensure_bgr=False, copy=False)
    # original = cv2.imread("/root/houghtest6.jpeg")
    if original is None:
        raise RuntimeError("图片读取失败")
    img_s_5 =original.copy()

    sobel_x = cv2.Sobel(original, cv2.CV_16S, 1, 0)
    sobel_y = cv2.Sobel(original, cv2.CV_16S, 0, 1)

    # 转换数据类型
    abs_sobel_x = cv2.convertScaleAbs(sobel_x)
    abs_sobel_y = cv2.convertScaleAbs(sobel_y)

    # 合成结果
    sobel_combined = cv2.addWeighted(abs_sobel_x, 0.5, abs_sobel_y, 0.5, 0)
    # sobel_combined = cv2.Canny(original, 180, 60)
    # sobel_combined = cv2.cvtColor(sobel_combined, cv2.COLOR_GRAY2BGR)
    img_s_1 = sobel_combined.copy()
    gray = cv2.cvtColor(sobel_combined, cv2.COLOR_BGR2GRAY)

    ret,img1=cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    img_s_2 =img1.copy()
    kernel7 = np.ones((3, 3), np.uint8)
    # 自定义结构元素
    # kernel7 = np.array([[1, 0, 1],
    #                 [0, 1, 0],
    #                 [1, 0, 1]], dtype=np.uint8)
    processed = img1
    # processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel7)
    # processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel7)
    # processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel7)
    processed = cv2.dilate(processed, kernel7, iterations=1)
    processed = cv2.erode(processed, kernel7, iterations=1)
    processed = cv2.erode(processed, kernel7, iterations=1)
    processed = cv2.dilate(processed, kernel7, iterations=1)
    # processed = cv2.erode(processed, kernel7, iterations=1)
    # processed = cv2.dilate(processed, kernel7, iterations=1)
    eroded=processed
    img_s_3 =eroded.copy()


    hough_input = cv2.GaussianBlur(eroded, (5, 5), 1.0)

    circles = cv2.HoughCircles(
        hough_input,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=10,
        param1=100,
        param2=25,
        minRadius=20,
        maxRadius=40,
    )

    output = cv2.cvtColor(
        hough_input,
        cv2.COLOR_GRAY2BGR,
    )

    if circles is not None:
        circles = np.round(circles[0]).astype(np.int32)

        for x, y, radius in circles:
            cv2.circle(
                output,
                (x, y),
                radius,
                (0, 0, 255),
                2,
            )
            cv2.drawMarker(
                output,
                (x, y),
                (255, 0, 0),
                cv2.MARKER_CROSS,
                10,
                2,
            )
        for x, y, radius in circles:
            cv2.circle(
                img_s_5,
                (x, y),
                radius,
                (0, 0, 255),
                2,
            )
            cv2.drawMarker(
                img_s_5,
                (x, y),
                (255, 0, 0),
                cv2.MARKER_CROSS,
                10,
                2,
            )
    t1 =time.ticks_ms()
    t = t1-t0
    large_img = np.zeros((720, 640, 3), np.uint8)
    img_s_2 = cv2.cvtColor(img_s_2,cv2.COLOR_GRAY2BGR)
    img_s_3 = cv2.cvtColor(img_s_3,cv2.COLOR_GRAY2BGR)
    large_img[0:240,0:320] = img_s_1
    large_img[0:240,320:640] = img_s_2
    large_img[240:480,0:320] = img_s_3
    large_img[240:480,320:640] = output
    large_img[480:720,0:320] = img_s_5

    cv2.putText(large_img,"time:"+str(t)+"ms",(320,500), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    
    cv2.putText(large_img,"fps:"+str(round(1000/t,2)),(320,540), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    output_img = image.cv2image(
        large_img,
        bgr=True,
        copy=True,
    )

    # while not app.need_exit():
    disp.show(output_img)