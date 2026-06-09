import cv2 as cv

squares_x=10
squares_y=8

square_length = 0.04
marker_length = 0.02

dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
board = cv.aruco.CharucoBoard((squares_x, squares_y), square_length, marker_length, dictionary)
img = board.generateImage((2000, 1600))

cv.imwrite('board.png', img)