"""
validacion.py
Validación matemática de los métodos numéricos de mathematics.py (AeroPy-I).

Cada método se prueba con un problema cuya solucion exacta ya se conoce, y se compara:
  - la implementación propia (my_...) con la solución exacta
  - la implementación propia con la de NumPy/SciPy

Ejecutar:  python validacion.py
"""
import numpy as np
from mathematics import *

resultados = []        # (apartado, prueba, ¿ok?)


# ============================================================
# HERRAMIENTAS DE LA VALIDACIÓN
# ============================================================

def comprobar(apartado, prueba, obtenido, esperado, tol):
    """Compara un resultado con su valor esperado y guarda si pasa la prueba."""
    error = float(np.max(np.abs(np.asarray(obtenido, dtype=float) - np.asarray(esperado, dtype=float))))
    ok = error <= tol
    resultados.append((apartado, prueba, ok))
    estado = "OK   " if ok else "FALLO"
    print(f"   [{estado}] {prueba:<46} error = {error:.2e}  (tol {tol:.0e})")


def titulo(texto):
    print()
    print(texto)
    print("-" * 78)


# ============================================================
# APARTADO 1: SISTEMAS LINEALES
# Sistema A·x = b con solución exacta conocida (comprobable a mano): x = (1, 2, 3).
# Matriz diagonalmente dominante para que Jacobi y Gauss-Seidel converjan.
# ============================================================
titulo("Apartado 1 · Sistemas lineales  (solución exacta x = [1, 2, 3])")

A = np.array([[10.0, 2.0, 1.0],         # 10·x1 + 2·x2 + 1·x3 = 17
              [ 1.0, 8.0, 2.0],         #  1·x1 + 8·x2 + 2·x3 = 23
              [ 2.0, 1.0, 9.0]])        #  2·x1 + 1·x2 + 9·x3 = 31
b = np.array([17.0, 23.0, 31.0])        # términos independientes (dato)
x_exacta = np.array([1.0, 2.0, 3.0])    # solución exacta: la referencia con la que se compara

comprobar("Apartado 1", "my_gauss", my_gauss(A, b), x_exacta, tol=1e-12)
comprobar("Apartado 1", "my_jacobi", my_jacobi(A, b), x_exacta, tol=1e-12)
comprobar("Apartado 1", "my_gauss_seidel", my_gauss_seidel(A, b), x_exacta, tol=1e-12)
comprobar("Apartado 1", "Gauss (NumPy)", Gauss(A, b), x_exacta, tol=1e-12)
comprobar("Apartado 1", "LU (SciPy)", LU(A, b), x_exacta, tol=1e-12)

# ============================================================
# APARTADO 2: Regresión Lineal
# Recta y = m·x + n con solución exacta conocida (comprobable a mano): m = 2, n = 1.
# ============================================================
titulo("Apartado 2 · Regresión lineal  (solución exacta y = 2 * x + 1)")

x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])          # abscisas (dato)
y = np.array([1.0, 4.0, 3.0, 8.0, 9.0])          # ordenadas (dato)  

m_exacta = 2.0                                   # pendiente exacta
n_exacta = 1.0                                   # ordenada en el origen exacta

comprobar("Apartado 2", "my_regresion", my_regresion(x, y), (m_exacta, n_exacta), tol=1e-12)
comprobar("Apartado 2", "Regresión (NumPy)", np_regresion(x, y), (m_exacta, n_exacta), tol=1e-12)

# ============================================================
# APARTADO 3: INTERPOLACIÓN 1D
# Polinomio p(x) = x^2 -2·x + 3 con valores exactos conocidos (comprobables a mano).
# ============================================================
titulo("Apartado 3 · Interpolación 1D  (polinomio exacto p(x) = x^2 - 2·x + 3)")

x = np.array([0.0, 1.0, 2.0])                       # abscisas de los nodos (dato)
y = np.array([3.0, 2.0, 3.0])                       # ordenadas de los nodos (dato)
k = np.array([0.5, 1.0, 2.0])                       # puntos de evaluación (dato)
l_exacta = np.array([2.5,  2.0, 3.0])               # solución exacta lineal a trozos (recta entre (0,3) y (1,2))

comprobar("Apartado 3", "my_vandermonde", my_vandermonde(x, y, k), l_exacta, tol=1e-12)
comprobar("Apartado 3", "my_lagrange", my_lagrange(x, y, k), l_exacta, tol=1e-12)
comprobar("Apartado 3", "Interpolación (NumPy)", np_interpolacion(x, y, k), l_exacta, tol=1e-12)

# ============================================================
# APARTADO 4: ECUACIÓN NO LINEAL
# Ecuación f(x) = x^2 - 4 = 0 con raíz exacta positiva conocida (comprobable a mano): x = 2.
# El intervalo [0, 3] cumple Bolzano.
# ============================================================
titulo("Apartado 4 · Ecuación no lineal  (raíz exacta de f(x) = x^2 x- 4 = 0 es x = 2)")

f = lambda x: x**2 - 4.0                            # función no lineal (dato)
x_N = 3.0                                           # Punto inicial para Newton-Raphson (dato)
x_B = (0.0, 3.0)                                    # Intervalo para Bisección (dato)
x_exacta = 2.0                                      # raíz exacta positiva

comprobar("Apartado 4", "my_bisection", my_bisection(f, x_B[0], x_B[1])[0], x_exacta, tol=1e-12)
comprobar("Apartado 4", "my_newton_raphson", my_newton(f, x_N)[0], x_exacta, tol=1e-12)
comprobar("Apartado 4", "Bisección (SciPy)", sp_bisection(f, x_B[0], x_B[1]), x_exacta, tol=1e-12)
comprobar("Apartado 4", "Newton-Raphson (SciPy)", sp_newton(f, x_N), x_exacta, tol=1e-12)

# ============================================================
# APARTADO 5: Derivacion Numérica
# Polinomio f(x) = x^2 + x + 1 con derivada exacta es f'(x) = 2·x + 1 (comprobable a mano).
# ============================================================
titulo("Apartado 5 · Derivación numérica  (derivada exaacta de f(x) = x^2 + x + 1 es f'(x) = 2·x + 1)")

x = np.array([0.0, 2.0, 4.0, 6.0, 8.0])             # abscisas equiespaciadas con dx = 2.0 (dato)
y = x**2 + x + 1.0                                  # ordenadas [1.0, 7.0, 21.0, 43.0, 73.0] (dato)
dy_exacta = 2.0 * x + 1.0                           # derivada exacta

comprobar("Apartado 5", "my_derivada", my_derivada(x, y), dy_exacta, tol=1e-12)
comprobar("Apartado 5", "Derivación (NumPy)", np_derivada(x, y), dy_exacta, tol=1e-12)

# ============================================================
# APARTADO 6: Integración numérica
# Polinomio f(x) = 2·x + 1 en [0,3] con integral exacta 12 (comprobable a mano).
# Polinomio g(x) = 4·x^3 en [0,2] con integral exacta 16 (comprobable a mano).
# Para Trapecio usaremos n = 3 y para Simpson n = 4 (número par de subintervalos).
# ============================================================
titulo("Apartado 6 · Integración numérica  (integral exacta de f(x) = 2·x + 1 en [0,3] es 12)")

f = lambda x: 2.0 * x + 1.0                          # función lineal (dato)
g = lambda x: 4.0 * x**3                             # función cúbica (dato)
f_exacta = 12.0                                      # integral exacta de f(x) en [0,3]
g_exacta = 16.0                                      # integral exacta de g(x) en [0,2]

comprobar("Apartado 6", "my_trapecio (lineal)", my_trapecio(f, 0.0, 3.0, 3), f_exacta, tol=1e-12)
comprobar("Apartado 6", "my_trapecio (cúbica)", my_trapecio(g, 0.0, 2.0, 3), g_exacta, tol=1e-12)
comprobar("Apartado 6", "my_simpson (lineal)", my_simpson(f, 0.0, 3.0, 4), f_exacta, tol=1e-12)
comprobar("Apartado 6", "my_simpson (cúbica)", my_simpson(g, 0.0, 2.0, 4), g_exacta, tol=1e-12)
comprobar("Apartado 6", "Simpson (SciPy, lineal)", sp_simpson(f, 0.0, 3.0, 4), f_exacta, tol=1e-12)
comprobar("Apartado 6", "Simpson (SciPy, cúbica)", sp_simpson(g, 0.0, 2.0, 4), g_exacta, tol=1e-12)

# ============================================================
# APARTADO 7: INTEGRAL ACUMULADA
# Función lineal f(x) = 2·x + 1 en [0, 3], cuya primitiva es F(x) = x^2 + x (comprobable a mano).
# Al ser lineal, la regla del trapecio acumulada da los valores exactos [0, 2, 6, 12].
# ============================================================
titulo("Apartado 7 · Integral acumulada  (∫_0^x (2t + 1) dt = x^2 + x)")

x = np.array([0.0, 1.0, 2.0, 3.0])                 # abscisas (dato)
y = 2.0 * x + 1.0                                  # ordenadas: [1, 3, 5, 7] (dato)
I_exacta = x**2 + x                                # integral acumulada exacta: [0, 2, 6, 12]

comprobar("Apartado 7", "sp_trapecio_acumulado", sp_trapecio_acumulado(x, y), I_exacta, tol=1e-12)
