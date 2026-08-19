import os
import cv2

DATA_DIR = './data'

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 26
dataset_size = 20

# --- Window setup ---
cv2.namedWindow('frame', cv2.WINDOW_NORMAL)
cv2.resizeWindow('frame', 620, 360)

# --- Camera setup ---
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# --- Exit flag ---
exit_program = False

for j in range(number_of_classes):

    if exit_program:
        break

    class_dir = os.path.join(DATA_DIR, str(j))

    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print('Collecting data for class {}'.format(j))

    # --------------------------------
    # READY SCREEN
    # --------------------------------
    while True:

        ret, frame = cap.read()

        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        cv2.putText(
            frame,
            f'Class {j} - Ready? Press "Q" to start',
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            'Press ESC to EXIT',
            (50, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        cv2.imshow('frame', frame)

        key = cv2.waitKey(25) & 0xFF

        # Q = start collecting
        if key == ord('q'):
            break

        # ESC = exit program
        if key == 27:
            print("👋 Exiting program...")
            exit_program = True
            break

    if exit_program:
        break

    # --------------------------------
    # COLLECT DATA
    # --------------------------------
    counter = 0

    while counter < dataset_size:

        ret, frame = cap.read()

        if not ret:
            print("⚠️ Failed to grab frame.")
            break

        cv2.putText(
            frame,
            f'Collecting Class {j}: {counter + 1}/{dataset_size}',
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            'Press ESC to EXIT',
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        cv2.imshow('frame', frame)

        # Save image
        cv2.imwrite(
            os.path.join(
                class_dir,
                '{}.jpg'.format(counter)
            ),
            frame
        )

        counter += 1

        key = cv2.waitKey(25) & 0xFF

        # ESC = exit
        if key == 27:
            print("👋 Exiting program...")
            exit_program = True
            break

    if exit_program:
        break

# --------------------------------
# CLEAN UP
# --------------------------------

cap.release()
cv2.destroyAllWindows()

print("✅ Program stopped.")