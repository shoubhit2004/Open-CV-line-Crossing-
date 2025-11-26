import cv2

video_path = 0 

cap = cv2.VideoCapture("D:\PYTHON\LINEDETECTION RAW VIDEO.mp4")
line_x = 250
crossed = False


fgbg = cv2.createBackgroundSubtractorMOG2()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video nahi chali!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    fgmask = fgbg.apply(blur)

    _, thresh = cv2.threshold(fgmask, 50, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


    cv2.line(frame, (line_x, 0), (line_x, frame.shape[0]), (0, 255, 0), 2)

    for cnt in contours:
        if cv2.contourArea(cnt) < 1000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2

        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        if abs(cx - line_x) < 5:
            crossed = True

    if crossed:
        cv2.putText(frame, "Line Crossed!", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Line Detection from Video", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
