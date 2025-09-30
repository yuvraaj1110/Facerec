import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera still not opening")
else:
    ret, frame = cap.read()
    print("✅ Capture success:", ret, "Frame is None?", frame is None)
    cv2.imshow("Test", frame)
    cv2.waitKey(2000)
    cap.release()
    cv2.destroyAllWindows()
