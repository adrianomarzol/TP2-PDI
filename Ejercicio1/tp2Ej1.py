import matplotlib.pyplot as plt
import numpy as np
import cv2

imagen = cv2.imread("Ejercicio1/monedas.jpg")

imagen_RGB = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
imagen_gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

fig, axes = plt.subplots(1, 2, figsize = (12, 6))

axes[0].imshow(imagen_RGB)
axes[1].imshow(imagen_gris, cmap = "gray")

plt.show()
