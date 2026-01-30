import cv2

cap = cv2.VideoCapture("videos/traffic.mp4")

min_width = 80
min_height = 80
count_line_position = 550

algo = cv2.createBackgroundSubtractorMOG2()

vehicle_count = 0

def center(x, y, w, h):
    cx = x + int(w / 2)
    cy = y + int(h / 2)
    return cx, cy

detects = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 5)
    img_sub = algo.apply(blur)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(img_sub, kernel)
    closing = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closing, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cv2.line(frame, (25, count_line_position), (1200, count_line_position), (255, 127, 0), 3)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= min_width and h >= min_height:
            cx, cy = center(x, y, w, h)
            detects.append((cx, cy))
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    for (cx, cy) in detects:
        if cy > count_line_position - 6 and cy < count_line_position + 6:
            vehicle_count += 1
            detects.remove((cx, cy))

    cv2.putText(frame, "Vehicle Count : " + str(vehicle_count),
                (450, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)

    cv2.imshow("Vehicle Detection & Counting", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()