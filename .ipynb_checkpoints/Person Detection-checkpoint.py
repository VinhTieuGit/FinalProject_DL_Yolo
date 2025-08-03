# import the necessary packages
import argparse
import time

import cv2
import imutils
import numpy as np

# [TẠO ARGUMENT CHẠY TRONG CMD]
# ap = argparse.ArgumentParser()
# ap.add_argument("-i", "--input", required=True,
#                 help="path to input video")
# ap.add_argument("-o", "--output", required=True,
#                 help="path to output video")
# ap.add_argument("-y", "--yolo", required=True,
#                 help="path to yolo directory")
# ap.add_argument("-c", "--confidence", default=0.5,
#                 help="minimum accuracy")
# ap.add_argument("-t", "--threshold", default=0.3,
#                 help="threshold when apply non-maxima suppression")
# ap.add_argument("-d", "--display", type=int, default=1,
#                 help="whether or not output frame should be display")
# args = vars(ap.parse_args())

# [KHAI BÁO ĐƯỜNG DẪN]
coco_name = "yolo-coco/coco.names"
weight = "yolo-coco/yolov3.weights"
cfg = "yolo-coco/yolov3.cfg"

# [1] TẠO LABELS
LABELS = open(coco_name).read().strip().split("\n")
print(LABELS)
# tạo màu cho labels
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(LABELS), 3),
                           dtype="uint8")

# [2] KHAI BÁO NET
print("[INFO] Loading YOLO from disk...")
net = cv2.dnn.readNetFromDarknet(cfg, weight)
# Chọn output layers names
ln = net.getLayerNames()  # Tạo để hợp thức hóa phần dưới
# net.getUnconnectedOutLayers() => trả về array [1,] index của OutLayers
# Tạo vòng loop, lấy số index = truy cập vào index array i[0] rồi -1
ln = [ln[i[0] - 1] for i in net.getUnconnectedOutLayers()]

# [3] LOAD VIDEO
#vs = cv2.VideoCapture(args["input"])
# Bật camera laptop
vs = cv2.VideoCapture(0)
writer = None
(W, H) = (None, None)

# [COPY PASTE] try to determine the total number of frames in the video file
try:
    prop = cv2.cv.CV_CAP_PROP_FRAME_COUNT if imutils.is_cv2() \
        else cv2.CAP_PROP_FRAME_COUNT
    total = int(vs.get(prop))
    print("[INFO] {} total frames in video".format(total))
# an error occurred while trying to determine the total
# number of frames in the video file
except:
    print("[INFO] could not determine # of frames in video")
    print("[INFO] no approx. completion time can be provided")
    total = -1

# [4] TẠO LIST OBJECT CẦN DETECT
objects = []
#for i in ["bicycle", "car", "motorbike", "bus", "truck"]:
for i in ["bicycle", "person"]:
    objects.append(LABELS.index(i))
print("[INFO] indexes các target object", objects)

# [5] VÒNG LẬP QUA TẤT CẢ FRAME
while True:
    (success, frame) = vs.read()
    # Nếu success không còn = hết video
    if not success:
        break
    # Lấy frame dimention nếu còn trống
    if W is None or H is None:
        (H, W) = frame.shape[:2]

    # [6] TẠO BLOB -> FIT DỮ LIỆU CHO NET
    blob = cv2.dnn.blobFromImage(frame, 1 / 255., (416, 416),
                                 swapRB=True,
                                 crop=False)  # blob là 1 array chứa 3 layer grey của B-G-R (chuẩn channel blob)
    net.setInput(blob)
    start = time.time()
    layerOutputs = net.forward(ln)
    end = time.time()

    # [7] TẠO LIST RỖNG CHỨA THÔNG TIN
    boxes = []
    confidences = []
    classIDs = []

    # [8] LẤY THÔNG SỐ TỪ LAYEROUTPUTS
    for output in layerOutputs:
        # Cấu trúc 1 detection chứa 85 cột,
        # 4 cột đầu là tọa độ, cột 5 là giá trị confidence
        # 80 cột còn lại là xác xuất vật thể đc so sánh với mỗi class
        # Cấu trúc 1 detection [[cX,cY,W,H],[confi],[score,...last_score]]
        for detection in output:
            scores = detection[5:] # các độ chính xác bắt đầu từ ô thứ 6
            classID = np.argmax(scores) # trả về số index có score cao nhất
            confidence = scores[classID] # Dùng vị trí index để lấy ra score cao nhất

            # [9] CHỈ LẤY THÔNG TIN THEO ĐIỀU KIỆN OBJECT VÀ CONFIDENCE
            for object in objects:
                if classID == object and confidence > 0.5:
                    box = detection[:4] * np.array([W, H, W, H]) # phải nhân w, h gốc để ra đúng tọa độ ảnh gốc
                    (centerX, centerY, width, height) = box.astype("int") # thông tin X, Y sơ khai luôn là tọa độ của tâm hình vuông objec

                    # Xác định góc trái trên
                    x = int(centerX - (width / 2))
                    y = int(centerY - (height / 2))

                    # [10] THÊM KẾT QUẢ VÀO LIST SẴN CÓ
                    boxes.append([x, y, int(width), int(height)])
                    classIDs.append(classID)
                    confidences.append(float(confidence))

    # [11] NON-MAXIMA SUPRESSION => Các hộp trùng nhau nhiều gom làm 1
    idxs = cv2.dnn.NMSBoxes(boxes, confidences,
                            0.5, 0.3)

    #[12] VẼ + ĐIỀN THÔNG TIN KHUNG
    # Đảm bảo phải có 1 detection - video nên có đk này
    if len(idxs) > 0:
        # loop qua hết các indexes
        for i in idxs.flatten():
            # Xác định 4 điểm
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])

            # Vẽ khung và thêm thông tin
            color = [int(c) for c in COLORS[classIDs[i]]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = "{} : {:.4f}".format(LABELS[classIDs[i]], confidences[i])
            cv2.putText(frame, text, (x, y - 5), cv2.FONT_HERSHEY_PLAIN, 1, color, 2)

        # SHOW QUÁ TRÌNH CONVERT
        if True:
            # show
            cv2.imshow("Frame", frame)
            key = cv2.waitKey(1) & 0xFF

            # if the `q` key was pressed, break from the loop
            if key == ord("q"):
                break

        # # check if the video writer is None [copy paste]
        # if writer is None:
        #     # initialize our video writer
        #     fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        #     writer = cv2.VideoWriter(args["output"], fourcc, 30,
        #                              (frame.shape[1], frame.shape[0]), True)
        #     # some information on processing single frame [copy paste]
        #     if total > 0:
        #         elap = (end - start)
        #         print("[INFO] single frame took {:.4f} seconds".format(elap))
        #         print("[INFO] estimated total time to finish: {:.4f}".format(
        #             elap * total))
        # # write the output frame to disk
        # writer.write(frame)
# release the file pointers
print("[INFO] cleaning up...")
writer.release()
vs.release()
