import matplotlib.pyplot as plt
import numpy as np
import cv2

def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=True, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:        
        plt.show(block=blocking)

def segmentar_monedas_y_dados(imagen):
  """
    Segmenta monedas usando HoughCircles y dados usando HoughLinesP.
    
    Parámetros:
        imagen: Imagen BGR cargada con cv2.imread().
        
    Retorna:
        contornos_monedas: Lista de contornos (arrays Nx1x2 int32) de cada moneda.
        contornos_dados: Lista de contornos (arrays Nx1x2 int32) de cada dado.
    """
  gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
  alto, ancho = gray.shape

  # =========================================================================
  # 1. SEGMENTACIÓN DE MONEDAS CON HOUGH CIRCLES
  # =========================================================================
  blur_monedas = cv2.GaussianBlur(gray, (9, 9), 2)
  min_r = int(ancho * 0.032)
  max_r = int(ancho * 0.052)
  min_dist = int(ancho * 0.085)

  circulos = cv2.HoughCircles(
      blur_monedas,
      cv2.HOUGH_GRADIENT,
      dp=1.2,
      minDist=min_dist,
      param1=90,
      param2=48,
      minRadius=min_r,
      maxRadius=max_r,
  )

  contornos_monedas = []
  mascara_exclusion = np.zeros_like(gray)

  if circulos is not None:
    circulos = np.uint16(np.around(circulos)).reshape(-1, 3)
    for x, y, r in circulos:
      x, y, r = int(x), int(y), int(r)

      # Generar el contorno circular exacto de la moneda (formato estándar Nx1x2 int32)
      cnt_moneda = cv2.ellipse2Poly((x, y), (r, r), 0, 0, 360, 5)
      contornos_monedas.append(cnt_moneda.reshape(-1, 1, 2).astype(np.int32))

      # Agregar la moneda con margen (+14 px) a la máscara para borrarla antes de buscar dados
      cv2.circle(mascara_exclusion, (x, y), r + 14, 255, thickness=-1)

  # =========================================================================
  # 2. SEGMENTACIÓN DE DADOS CON HOUGH LINES
  # =========================================================================
  blur_dados = cv2.GaussianBlur(gray, (5, 5), 1.5)
  bordes = cv2.Canny(blur_dados, 60, 150)

  # Enmascarar las monedas para dejar únicamente los bordes rectos de los dados
  bordes_dados = cv2.bitwise_and(bordes, cv2.bitwise_not(mascara_exclusion))

  min_largo_linea = int(ancho * 0.022)
  max_hueco = int(ancho * 0.015)

  lineas = cv2.HoughLinesP(
      bordes_dados,
      rho=1,
      theta=np.pi / 180,
      threshold=35,
      minLineLength=min_largo_linea,
      maxLineGap=max_hueco,
  )

  mascara_segmentos = np.zeros_like(gray)
  if lineas is not None:
    for linea in lineas:
      x1, y1, x2, y2 = linea[0]
      # Dibujar cada segmento detectado con grosor proporcional al tamaño de la imagen
      grosor = max(5, int(ancho * 0.015))
      cv2.line(mascara_segmentos, (x1, y1), (x2, y2), 255, thickness=grosor)

  # Unir los segmentos rectos que pertenecen al mismo dado mediante cierre morfológico
  k_size = max(15, int(ancho * 0.035) | 1)  # Asegura tamaño impar
  kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
  dados_cerrados = cv2.morphologyEx(
      mascara_segmentos, cv2.MORPH_CLOSE, kernel_cierre
  )

  cnts_crudos, _ = cv2.findContours(
      dados_cerrados, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )

  area_minima_dado = (ancho * 0.045) ** 2
  contornos_dados = [
      cv2.convexHull(c)
      for c in cnts_crudos
      if cv2.contourArea(c) > area_minima_dado
  ]

  return contornos_monedas, contornos_dados

