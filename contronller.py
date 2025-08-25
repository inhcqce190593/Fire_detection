import cv2
import math
import pyfirmata

# Initialize the YOLO model for fire detection
model = YOLO('fire.pt')

# Initialize the webcam
cap = cv2.VideoCapture(0)

# Reading the classes
classnames = ['fire']

# Connect to Arduino board
comport = 'COM7'  # Thay 'COM3' thành 'COM7'
board = pyfirmata.Arduino(comport)

# Define LED pins
led_pins = [8, 9, 10, 11, 12]
leds = [board.get_pin(f'd:{pin}:o') for pin in led_pins]

def led(fingerUp):
    for i, pin in enumerate(led_pins):
        if fingerUp[i] == 1:
            leds[i].write(1)
        else:
            leds[i].write(0)

# Initialize variables for tracking fire movement
prev_box_size = None

while True:
    ret, frame = cap.read()
    frame = cv2.resize(frame, (640, 480))
    result = model(frame, stream=True)

    # Getting bbox, confidence, and class names informations to work with
    for info in result:
        boxes = info.boxes
        for box in boxes:
            confidence = box.conf[0]
            confidence = math.ceil(confidence * 100)
            Class = int(box.cls[0])
            if confidence > 50:  # Threshold for confidence
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 5)
                cv2.putText(frame, f'{classnames[Class]} {confidence}%', (x1 + 8, y1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

                # Track movement of fire by comparing box sizes
                box_size = (x2 - x1) * (y2 - y1)
                if prev_box_size is not None:
                    if box_size > prev_box_size:
                        print("Fire is approaching!")
                    elif box_size < prev_box_size:
                        print("Fire is moving away!")
                prev_box_size = box_size

                # Control LEDs based on finger count
                fingerUp = [1, 1, 1, 1, 1]  # Assuming all fingers are up
                led(fingerUp)

    # Show the frame
    cv2.imshow('frame', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam
cap.release()
cv2.destroyAllWindows()
