import matplotlib.pyplot as plt
import numpy as np
import cv2

imagen = cv2.imread("TrabajoPractico_2/Ejercicio1/monedas.jpg")

imagenRgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
imagenGris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

fig, axes = plt.subplots(1, 2, figsize = (12, 6))

axes[0].imshow(imagenRgb)
axes[1].imshow(imagenGris, cmap = "gray")

plt.show()

imagenBlur = cv2.medianBlur(imagenGris, 17)

imagenUmbraladoLocal = cv2.adaptiveThreshold(imagenBlur, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV,
                                       9, 2)

plt.imshow(imagenUmbraladoLocal, cmap = "gray")
plt.show()
