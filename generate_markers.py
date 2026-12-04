import cv2

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

for marker_id in [23, 24]:

    marker = cv2.aruco.generateImageMarker(
        dictionary,
        marker_id,
        600
    )

    marker = cv2.copyMakeBorder(
        marker,
        100, 100, 100, 100,
        cv2.BORDER_CONSTANT,
        value=255
    )

    cv2.imwrite(f"marker_{marker_id}.png", marker)

    print(f"Marker {marker_id} generated")