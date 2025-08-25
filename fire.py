import cv2

# Khởi tạo bộ phát hiện ngọn lửa
fire_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fire.xml')

video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    frame = cv2.flip(frame, 1)

    # Sử dụng bộ phát hiện ngọn lửa để nhận diện ngọn lửa trong khung
    fires = fire_cascade.detectMultiScale(frame, scaleFactor=1.2, minNeighbors=5)

    # Vẽ hình chữ nhật xung quanh ngọn lửa được nhận diện
    for (x, y, w, h) in fires:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        # Thực hiện các hành động cần thiết khi phát hiện ngọn lửa, ví dụ như gửi tín hiệu đến bộ điều khiển

    # Hiển thị khung hình
    cv2.imshow("frame", frame)
    k = cv2.waitKey(1)
    if k == ord("q"):
        break

# Giải phóng tài nguyên
video.release()
cv2.destroyAllWindows()
