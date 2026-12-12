"""
mathematics.py
Funciones matemáticas utilizadas en el proyecto AeroPy-I.

Contenido:
  Apartado 1: Resolución de sistemas lineales
      1.1 Implementacion propia (my_gauss, my_jacobi, my_gauss_seidel)
      1.2 Implementacion con Numpy/ SciPy (LU, Gauss)
      
  Apartado 2: Regresíon Lineal
      2.1 Implementación propia (my_regresion)
      2.2 Implementación con Numpy (np.polyfit)
      
  Apartado 3: Interpolación 1D
      3.1 Implementación propia (my_vandermonde, my_lagrange)
      3.2 Implementación con Numpy (np.interp)
 
  Apartado 4: Ecuación No lineal
      4.1 Implementación propia (my_newton, my_bisection)
      4.2 Implementación con Numpy/ Scipy (sp_newton, sp_bisection)
 
  Apartado 5: Derivación Numérica
      5.1 Implementacion propia (my_d_retrasada, my_d_centrada, my_d_avanzada)
      5.2 Implementacion con Numpy (np.gradient)
  
  Apartado 6: Integración numérica
      6.1 Implementación propia (my_trapecio, my_simpson)
      6.2 Implementación con NumPy / SciPy (np_trapecio, sp_simpson)

  Apartado 7: Integral acumulada
      7.1 Implementación propia (my_trapecio_acumulado)
      7.2 Implementación con SciPy (sp_trapecio_acumulado)
"""
import numpy as np
import scipy as sp
from scipy.linalg import lu_factor, lu_solve

# ============================================================
# APARTADO 1: Resolución de sistemas lineales
# ============================================================

# --- 1.1 Implementación propia ---

def my_gauss(A: np.ndarray, b: np.ndarray):
    A = np.array(A, dtype=float, copy=True)                           # Hacemos una copia para no editar la matriz y el vector original
    b = np.array(b, dtype=float, copy=True)
    n = len(b)                                                        # n es el número de incógnitas

    def forward(M, y, k):                                             # Forward: Eliminación hacia adelante (hacer ceros por debajo de la diagonal) con M matriz que usamos, y términos indep, k fila y columna en la que trabajamos. 
        if k >= n - 1:                                                # Paramos al llegar a la última columna
            return M, y
       
        pivote = k + np.argmax(np.abs(M[k:, k]))                      # M[k:,k] selecciona elementos de la columna k desde la fila k hasta el final, se busca el mayor elemento y su posición, sumamos k para obtener la posición real, no la de python
        if pivote != k:                                               # Intercambiamos filas poniendo la fila con mayor abs en k, comprobando si el pivote y k están en la misma posición
            M[[k, pivote]] = M[[pivote, k]]                           # También se intercambia y porque cada fila de M tiene asociado un valor de y
            y[[k, pivote]] = y[[pivote, k]]

        factor = M[k + 1:, k] / M[k, k]                              # Se calculan los factores necesarios para eliminar los elementos debajo del pivote 
        M[k + 1:, k:] -= factor[:, None] * M[k, k:]                  # Restamos las filas para obtener la matriz triangular superior. Usamos "factor[:, None]" porque necesitamos convertir el vector de factores en una columna para que NumPy pueda multiplicarlo correctamente
        y[k + 1:] -= factor * y[k]                                    
        return forward(M, y, k + 1)                                  # Una vez se termina una columna se pasa a la siguiente

    def backward(U, y, x, i):                                                # U es la matriz triangular superior, y el vector transformado, x donde guardaremos las soluciones e i la incógnita en la que trabajamos
        if i < 0:                                                            # Si i < 0 significa que ya calculamos todas las incógnitas
            return x      
                                                                            # Aplicamos la fórmula de sustitución regresiva:
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]           # Despejamos x[i]: a y[i] (término independiente actual) le restamos las incógnitas ya conocidas (x[i+1:]) por sus coeficientes (U[i, i+1:]) y dividimos por U[i, i]
        return backward(U, y, x, i - 1)                                     # Pasamos a la incógnita anterior
    
    U, y = forward(A, b, 0)                                                 # Primero ejecutamos forward y después backward, siendo np.zeros donde guardaremos los reultados y n-1 donde emepzamos (la última incógnita)
    return backward(U, y, np.zeros(n), n - 1)
  
def my_jacobi(A: np.array, b: np.array, tolerancia=1e-12, max_iter=100):
    n = len(b)
    D = np.diag(A)                                                                      # D es el vector que contiene los elementos de la diafonal principal de A
    R = A - np.diag(D)                                                                  # R es la matriz con el resto de elementos

    def iterar(x_2, x_1, k):                                                            # x_2 es la aproximación anterior, x_1 es la actual y k el número de iteración
        if np.linalg.norm(x_1 - x_2) <= tolerancia or k >= max_iter:                    # Primero se calcula la distancia entre x_1 y x_2. Paramos si es menor que la tolerancia y hemos convergido o si se ha sobrepasado el máximo de iteraciones
            return x_1
        siguiente_x = (b - np.dot(R, x_1)) / D                                          # Se aplica la fórmula fundamental de Jacobi
        return iterar(x_1, siguiente_x, k + 1)                                          # Sigue iterando hasta que se cumpla la condición de parada

    return iterar(np.zeros(n), np.ones(n), 0)                                          # Empieza la iteración con un vector de ceros y otro de unos para que la distancia entre ambos sea grande y se pueda iterar.


def my_gauss_seidel(A: np.ndarray, b: np.ndarray, tol=1e-12, max_iter=100):
    n = len(b)
    L = np.tril(A)                                                  # L es la matriz triangular inferior contando la diagonal principal
    U = np.triu(A, k=1)                                             # U es la matriz triangular superior sin contar la diagonal (L*x = b - U*x)

    def sustituir(c, xn, i):                                        # Resuelve L*x = c por sustitución hacia delante (c término independiente, xn soluciones, i incógnita actual)
        if i >= n:                                                  # Si i >= n ya hemos calculado todas las incógnitas
            return xn
        xn[i] = (c[i] - np.dot(L[i, :i], xn[:i])) / L[i, i]         # Despejamos xn[i]: a c[i] le restamos los elementos antes de la diagonal (L[i, :i]) por las incógnitas ya calculadas (xn[:i]) y dividimos por L[i, i]
        return sustituir(c, xn, i + 1)                              # Una vez calculada una incógnita, pasamos a la siguiente

    def iterar(x, xn, k):                                           # x es la aproximación anterior, xn la actual y k el número de iteraciones
        if np.linalg.norm(xn - x) <= tol or k >= max_iter:          # Paramos si la distancia entre xn y x es menor que la tolerancia (hemos convergido) o si se ha sobrepasado el máximo de iteraciones
            return xn
        c = b - np.dot(U, xn)                                       # Calculamos el lado derecho de L*x = b - U*x
        x_sig = sustituir(c, np.zeros(n), 0)                        # Resolvemos el sistema triangular inferior para obtener la nueva aproximación
        return iterar(xn, x_sig, k + 1)                             # Seguimos iterando hasta alcanzar la tolerancia o el máximo de iteraciones

    return iterar(np.zeros(n), np.ones(n), 0)                       # Empezamos con un vector de ceros y otro de unos para que la distancia inicial sea grande y entre a iterar

# --- 1.2 Implementación con NumPy/ SciPy ---

def LU(A,b):
    lu, piv = sp.linalg.lu_factor(A)                         # lu_factor hace la factorización LU, lu almacena las matrices L y U y piv los intercambios de filas realizados
    x = sp.linalg.lu_solve((lu, piv), b)                     # Se resuelven los sistemas triangulares utilizando LU
    return x

def Gauss(A,b):
    x = np.linalg.solve(A,b)
    return x

# ============================================================
# APARTADO 2: Regresión Lineal
# ============================================================

# --- 2.1 Implementación propia ---
# Recta de mejor ajuste f = b1·v + b0 por mínimos cuadrados (sumas centradas):
# b1 = sum[(vi - vm)(fi - fm)] / sum[(vi - vm)**2]
# b0 = fm - b1·vm
# vi: valores de la variable independiente, fi: valores de la variable dependiente,
# vm: media de v, fm: media de f.

def my_regresion(v, f):
    """Recta de mínimos cuadrados f = b1·v + b0 con sumas centradas. Devuelve (b1, b0): pendiente y término independiente."""
    v = np.array(v, dtype=float)
    f = np.array(f, dtype=float)

    if v.ndim != 1 or f.ndim != 1 or len(v) != len(f):
        raise ValueError("v y f deben ser vectores unidimensionales de la misma longitud")
    if len(v) < 2:
        raise ValueError("Se necesitan al menos dos puntos")

    vm = v.mean()                                                   # media de v
    fm = f.mean()                                                   # media de f
    den_b1 = ((v - vm) ** 2).sum()                                  # denominador de la pendiente

    if abs(den_b1) < 1e-12:
        raise ValueError("Los valores de v deben ser distintos")

    b1 = ((v - vm) * (f - fm)).sum() / den_b1                       # pendiente
    b0 = fm - b1 * vm                                               # término independiente
    return b1, b0

### --- 2.2 Implementación con NumPy ---

def np_regresion(x, y):
    """Recta de mínimos cuadrados con np.polyfit. Devuelve (b1, b0)."""
    b1, b0 = np.polyfit(x, y, 1)                                    # 1 = grado del polinomio (recta)
    return b1, b0


# --- 2.2 Implementación con NumPy ---

def np_regresion(v, f):
    """Recta de mínimos cuadrados con np.polyfit. Devuelve (b1, b0)."""
    b1, b0 = np.polyfit(v, f, 1)               # 1 = grado del polinomio (recta)
    return b1, b0
  
# ============================================================
# APARTADO 3: Interpolación 1D
# ============================================================

# --- 3.1 Implementación propia ---

def my_vandermonde(x: np.ndarray, y: np.ndarray, k: np.ndarray) -> np.ndarray:
    # Definimos el número de nodos conocidos como N
    N = len(x)

    # Ya que x nos indica la coordenada de la abscisa de cada nodo, lo buscaremos convertir en columna debido a que en la matriz de vandermonde cada fila pertenece a un nodo y cada columna a un exponente, es por ello que además creamos la matriz exp.
    x_columna = np.array([x]).T       # Matriz (N,1) -> (x[0], x[1], ..., x[N-1])
    exp = np.arange(N)                # Vector 1D de forma (N,) que funciona como matriz de dim(1,N) -> (0, 1, 2, ..., N-1)

    # Creamos la matriz de Vandermonde. Tomamos los valores x de cada nodo, los colocamos por columnas y los elevamos a cada exponente desde 0 hasta N-1. Esto nos da una matriz cuadrada de dimensión (N, N).
    V = x_columna ** exp             

    # Resolvemos el sistema lineal V x a = y (donde y son las imágenes de los valores x de los nodos) para obtener los coeficientes (a[0], a[1], ..., a[N-1]) del polinomio interpolante. Cabe aclararar que para n puntos, el polinomio interpolante es de grado menor o igual a N-1.
    a = np.linalg.solve(V, y)           # Vector 1D de dimensión (N,) que contiene los coeficientes del polinomio interpolante.

    # Para poder evaluar el polinomio de coeficientes a en k puntos, debemos crear otra matriz de vandermonde, pero con vlaoeres k en lugar de x. Para ello, convertimos k en columna y lo elevamos a los exponentes.
    k_col = np.array([k]).T              # Dimensión: (M, 1)
    V_eval = k_col ** exp                # Dimensión: (M, N)

    # Realizamos el producto matricial entre la matriz de Vandermonde evaluada en k y los coeficientes del polinomio. Esto nos da como resultado el polinomio evaluado en los puntos k.
    p = V_eval @ a                           # Dimensión: (M,)

    return p

def my_lagrange(x:np.ndarray, y:np.ndarray, k:np.ndarray): # Con x= coordenadas de las abscisas de los nodos, y= imágenes de los nodos, k= puntos donde se evaluará el polinomio interpolante.

    N = len(x) # Definimos el número de nodos conocidos como N.

    #Empezamos creando los polinomios I sub k(x) para cada nodo. Nos enfocamos primero en el denominador:
    den = np.prod((np.array([x]).T -x) + np.identity(N), axis=1) #Creamos una matriz (N,N) en la cual cada fila i contiene los valores (x[i]-x[j]) para j=0,...,N-1. Luego, sumamos la matriz identidad para evitar que se genere un cero en la diagonal principal. Finalmente, calculamos el producto de cada fila para obtener el denominador de cada polinomio I sub k(x).

    #Creamos el numerador:
    #Distancia entre cada punto k y los nodos (k - x[0], k - x[1], ..., k - x[N-1])
    diff_eval = np.array([k]).T - x

    #Calculamos el producto (k - x(i)) en cada fila
    prod_total = np.prod(diff_eval, axis=1, keepdims=True)

    #Reemplazamos los ceros por 1.0 para evitar dividir entre cero cuando k coincide con un nodo
    diff_safe = np.where(diff_eval == 0, 1.0, diff_eval)
    num = prod_total / diff_safe

    #Creamos las bases de Lagrange dividiendo numerador por denominador.
    I = num / den

    #Cuando el punto k coincide con un nodo, el polinomio de Lagrange correspondiente debe ser 1 y los demás 0. Por lo tanto, cuando prod_total es cero (lo que significa que k coincide con un nodo), establecemos I en 1.0 para ese nodo
    I = np.where(diff_eval == 0, 1.0, I)

    #Sumamos los polinomios de Lagrange multiplicados por las imágenes de los nodos para obtener el polinomio interpolante evaluado en los puntos k.
    return I @ y

# --- 3.2 Implementación con NumPy ---

def np_interpolacion(x, y, k):
    """
    Interpolación 1D lineal a trozos con np.interp
    Si alguno de los puntos k está fuera del rango de x, np.interp devuelve el valor del extremo más cercano.

    Parámetros:
        x: array con las abscisas de los nodos
        y: array con las imágenes de los nodos 
        k: punto o array de puntos donde se quiere evaluar la interpolación
    """
    return np.interp(k, x, y)   

# ============================================================
# APARTADO 4: Ecuación No lineal
# ============================================================

# --- 4.1 Implementación propia ---

def derivada_centrada_función(f, x, h=1e-7):
    """
    Calcula la derivada de una función f en el punto x mediante
    diferencias finitas centrales (esquema de orden O(h^2)).
    """
    return (f(x + h) - f(x - h)) / (2 * h)

def my_newton(f, x0, tol=1e-12, max_iter=100, n_iter=0):
    """
    Calcula la raíz de f(x) = 0 mediante Newton-Raphson recursivo,
    utilizando derivación numérica interna.
    """
    
    derivada = derivada_centrada_función(f, x0)         # Llamamos internamente a la función de derivada en el punto actual x0

    if abs(derivada) <1e-12:
        raise ValueError("La derivada numérica se aproxima a cero. No se puede continuar.")

    if n_iter>=max_iter:
        raise ValueError("Newton no converge porque se ha alcanzado el límite de iteraciones")
      
    dx = -f(x0) / derivada
    x_siguiente = x0 + dx
    n_iter_siguiente = n_iter + 1
    
    # Paramos si el paso es menor que la tolerancia o si hemos alcanzado el máximo de iteraciones
    if abs(dx) <= tol or n_iter_siguiente >= max_iter:
        return x_siguiente, dx, n_iter_siguiente  
        
   
    return my_newton(f, x_siguiente, tol, max_iter, n_iter_siguiente)


def my_bisection(f, x1, x2, tol=1e-12, max_iter=100, n_iter=0):
    """
    Calcula la raíz de f(x) = 0 en el intervalo [x1, x2] mediante el método
    de Bisección recursivo
    """
    if n_iter == 0 and f(x1) * f(x2) >= 0:
        raise ValueError("El intervalo [x1, x2] no cumple el teorema de Bolzano (f(x1) y f(x2) deben tener signos opuestos).")
    if n_iter >= max_iter:
        raise ValueError("No converge: se alcanzó el límite de iteraciones.")

    
    xm = (x1 + x2) / 2.0                # Calculamos el punto medio del intervalo actual
    n_iter_siguiente = n_iter + 1

    # Paramos si el intervalo cumple la tolerancia o si xm es raíz exacta
    if abs(x2 - x1) <= tol or f(xm) == 0:
        return xm, abs(x2 - x1), n_iter_siguiente

    # Nos quedamos con el subintervalo que contiene la raíz (donde f cambia de signo)
    if f(xm) * f(x2) > 0:
        return my_bisection(f, x1, xm, tol, max_iter, n_iter_siguiente)
    else:
        return my_bisection(f, xm, x2, tol, max_iter, n_iter_siguiente)


# --- 4.2 Implementación con SciPy ---

from scipy.optimize import newton, bisect

def sp_newton(f, x0, tol=1e-12, max_iter=100):
    """Newton de SciPy (sin derivada analítica, usa el método de la secante)."""
    return newton(f, x0=x0, tol=tol, maxiter=max_iter)


def sp_bisection(f, x1, x2, tol=1e-12, max_iter=100):
    return bisect(f, a=x1, b=x2, xtol=tol, maxiter=max_iter)

# ============================================================
# APARTADO 5: Derivacion Numérica
# ============================================================

# --- 5.1 Implementación propia ---

def my_d_avanzada(y, dx):
   
    """Derivada en el PRIMER punto. Diferencia avanzada de 3 puntos, O(dx²) --- ERROR CUADRATICO."""
    return (-3 * y[0] + 4 * y[1] - y[2]) / (2 * dx)

def my_d_centrada(y, dx):
    
    """Derivada en los PUNTOS INTERIORES. Diferencia centrada de 3 puntos, O(dx²) --- ERROR CUADRATICO."""
    return list(map(lambda i: (y[i+1] - y[i-1]) / (2 * dx), range(1, len(y)-1)))

def my_d_retrasada(y, dx):
    
    """Derivada en el ÚLTIMO punto. Diferencia retrasada de 3 puntos, O(dx²) --- ERROR CUADRATICO."""
    return (y[-3] - 4 * y[-2] + 3 * y[-1]) / (2 * dx)

def my_derivada(x, y):
    """ Derivada numérica de y respecto a x (nodos equiespaciados) """
    if len(x) != len(y) or len(y) < 3:
        raise ValueError("x e y deben tener la misma longitud y al menos 3 puntos")
    dx = x[1] - x[0]
    if abs(dx) < 1e-10:
        raise ValueError("El paso no puede ser 0, se usa para dividir en la derivada")
    return [my_d_avanzada(y, dx)] + my_d_centrada(y, dx) + [my_d_retrasada(y, dx)]

# --- 5.2 Implementación con NumPy ---

def np_derivada(x, y):
   
    """Derivada de y respecto a x con NumPy.
    Centrada de 2º orden en el interior y de 3 puntos en los bordes."""
    return np.gradient(y, x, edge_order=2) #EDGE_ORDER=2 3 PUNTOS CON ERROR CUADRATICO, EDGE_ORDER=1 2 PUNTOS CON ERROR LINEAL


# ============================================================
# APARTADO 6: Integración numérica
# ============================================================

# --- 6.1 Implementación propia ---

def my_trapecio(f, a, b, n):

    """
    Calcula la integral definida de f(x) desde a hasta b usando la regla del trapecio (sumar área del rectángulo y el área del triángulo)
    con n subintervalos (puede ser par o impar)

    Para aplicar la regla de integración del trapecio todos los nodos deben estar equiespaciados

    Parámetros:
                f: función a integrar
                a: límite inferior de integración
                b: límite superior de integración
                n: número de subintervalos (hay n+1 nodos: x0, x1, ..., xn)

    Variables internas:
                h: delta x (distancia entre los nodos consecutivos de evaluación)
    """
    h= (b-a)/n
    y= list(map(lambda i: f(a+i*h), range(n+1))) #Calculamos f(xi) para todos los nodos con la función lambda y luego lo guardamos en una lista para finalmente realizar un slicing.

    return (h/2)*(y[0] + 2*sum(y[1:-1]) + y[-1]) # NODOS EXTREMOS (y(0) y y(n)) multiplicados por 1,
                                                 # NODOS INTERIORES y(1) a y(n-1) multiplicados por 2


def my_simpson(f, a, b, n):

    """
    Calcula la integral definida de f(x) desde a hasta b utilizando la regla de Simpson (con la aproximación de un polinomio de segundo grado)
    suma el área de la parábola que pasa por 3 nodos equiespaciados

    Utilizamos los mismos parámetros que en la función my_trapecio, con la restricción de que n debe ser necesariamente par
    y el número de nodos impar para así poder aplicar la regla de Simpson.

    """

    if n % 2 != 0:
        raise ValueError("El número de subintervalos debe ser necesariamente par (número de nodos impar) para utilizar Simpson")

    h= (b-a)/n
    y = list(map(lambda i: f(a + i*h), range(n+1)))   #Calculamos f en cada nodo y lo guardamos en una lista para luego realizar un slicing

    return (h/3)*(y[0] + 4*sum(y[1:-1:2]) + 2*sum(y[2:-1:2]) + y[-1]) # NODOS EXTREMOS (y(0) y y(n)) multiplicados por 1,
                                                                      # NODOS INTERIORES IMPARES y(1) a y(n-1) multiplicados por 4,
                                                                      # NODOS INTERIORES PARES y(2) a y(n-2) multiplicados por 2


# --- 6.2 Implementación con NumPy / SciPy ---

from scipy.integrate import simpson

def np_trapecio(f, a, b, n):

    """
    Integral definida por trapecios con Numpy 
    """
    x = np.linspace(a, b, n+1)          # Creamos los n+1 nodos equiespaciados
    return np.trapezoid(f(x), x)        # Evaluamos f en todos los nodos y aplicamos el trapecio de NumPy


def sp_simpson(f, a, b, n):

    """
    Calcula la integral definida por Simpson con SciPy.

    Utilizamos los mismos parámetros que en la función my_trapecio, con la restricción de que n debe ser
    necesariamente par (número de nodos impar) para poder aplicar la regla de Simpson.
    """
    if n % 2 != 0:
        raise ValueError("El número de subintervalos debe ser necesariamente par (número de nodos impar) para utilizar Simpson")

    x = np.linspace(a, b, n+1)          # Creamos los n+1 nodos equiespaciados
    return simpson(f(x), x=x)           # Evaluamos f en todos los nodos y aplicamos el Simpson de SciPy


# ============================================================
# APARTADO 7: Integral acumulada (Trapecios con NumPy)
# ============================================================

# --- 7.1 Implementación propia ---

from itertools import accumulate

def my_trapecio_acumulado(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Integral acumulada de y(x) desde x[0] hasta x[i] mediante la regla del trapecio con Numpy.

    Funciona tanto para nodos equiespaciados como no equiespaciados.
    Devuelve un array del mismo tamaño que x empezando en 0.0

    Parámetros:
                x: array 1D con los nodos independientes (ej. t_vuelo, N elementos)
                y: array 1D con los valores de la función en cada nodo (ej. v_vuelo, N elementos)
    """
    dx = np.diff(x)                                  # Ancho de cada subintervalo (distancia entre dos nodos consecutivos)
    altura_media = 0.5 * (y[:-1] + y[1:])            # Altura media (y[i] + y[i+1]) / 2 de cada trapecio (Media de las imágenes de los nodos consecutivos)
    areas_acumuladas = np.cumsum(altura_media * dx)  # Suma acumulada progresiva de las áreas (array con las áreas acumuladas hasta cada nodo)
    return np.concatenate(([0.0], areas_acumuladas)) # Añade el 0.0 inicial en x[0] para conservar los N elementos ya que no se puede calcular el área acumulada en el primer nodo (no hay trapecio antes de x[0])

def my_trapecio_acumulado2(x, y):
    """
    Integral acumulada de y(x) por la regla del trapecio sin Numpy.
    Devuelve una lista del mismo tamaño que x. El elemento i es la integral acumulada desde x[0] hasta x[i].
    """
    areas = map(lambda i: (y[i] + y[i + 1]) / 2 * (x[i + 1] - x[i]), range(len(x) - 1))
    return list(accumulate(areas, initial=0.0))

# --- 7.2 Implementación Scipy ---

from scipy.integrate import cumulative_trapezoid

def sp_trapecio_acumulado(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Integral acumulada de y(x) desde x[0] hasta x[i] mediante la regla del trapecio con SciPy.
    Funciona tanto para nodos equiespaciados como no equiespaciados.
    initial=0.0 asegura que el primer elemento del resultado sea 0.0, ya que la integral acumulada desde x[0] hasta x[0] es cero.
    """
    return cumulative_trapezoid(y, x, initial=0.0)

