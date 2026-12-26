import cv2


def gaussian(img, k=3):
    return cv2.GaussianBlur(img, (k, k), 0)


def median(img, k=3):
    return cv2.medianBlur(img, k)
