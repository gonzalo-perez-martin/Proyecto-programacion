"""
verify_math.py
Validación matemática de los métodos numéricos de mathematics.py (AeroPy-I).

Cada método propio (my_...) se prueba con un problema cuya solución exacta ya se conoce
(comprobable a mano) y se compara su resultado con esa solución exacta.

Tolerancia de las pruebas: 1e-14. El épsilon de máquina es ε ≈ 2.2e-16, pero es un error RELATIVO:
con números del orden de 1 a 10 el redondeo ya produce errores de 1e-16 a 1e-15. Por eso se usa
~100·ε = 1e-14, que deja margen al redondeo y demuestra que el método es casi exacto.

Ejecutar:  python verify_math.py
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

# .copy(): my_gauss modifica A y b por dentro; así cada método recibe el sistema original
comprobar("Apartado 1", "my_gauss", my_gauss(A.copy(), b.copy()), x_exacta, tol=1e-14)
# Jacobi y Gauss-Seidel son iterativos: se paran cuando el cambio entre iteraciones es menor que su
# tolerancia (por defecto 1e-12), así que el error queda en ~1e-14 a 1e-13. Para exigir 1e-14 se les pide 1e-14.
comprobar("Apartado 1", "my_jacobi", my_jacobi(A.copy(), b.copy(), tolerancia=1e-14), x_exacta, tol=1e-14)
comprobar("Apartado 1", "my_gauss_seidel", my_gauss_seidel(A.copy(), b.copy(), tol=1e-14), x_exacta, tol=1e-14)

# ============================================================
# APARTADO 2: Regresión Lineal
# Recta y = m·x + n con solución exacta conocida (comprobable a mano): m = 2, n = 1.
# ============================================================
titulo("Apartado 2 · Regresión lineal  (solución exacta y = 2 * x + 1)")

x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])          # abscisas (dato)
y = np.array([1.0, 4.0, 3.0, 8.0, 9.0])          # ordenadas (dato)  

m_exacta = 2.0                                   # pendiente exacta
n_exacta = 1.0                                   # ordenada en el origen exacta

comprobar("Apartado 2", "my_regresion", my_regresion(x, y), (m_exacta, n_exacta), tol=1e-14)

# ============================================================
# APARTADO 3: INTERPOLACIÓN 1D
# Polinomio p(x) = x^2 -2·x + 3 con valores exactos conocidos (comprobables a mano).
# ============================================================
titulo("Apartado 3 · Interpolación 1D  (polinomio exacto p(x) = x^2 - 2·x + 3)")

x = np.array([0.0, 1.0, 2.0])                       # abscisas de los nodos (dato)
y = np.array([3.0, 2.0, 3.0])                       # ordenadas de los nodos (dato)
k = np.array([0.5, 1.0, 2.0])                       # puntos de evaluación (dato)
p_exacta = k**2 - 2.0 * k + 3.0                     # polinomio exacto: [2.25, 2.0, 3.0]  (p(0.5) = 0.25 - 1 + 3)

# Vandermonde y Lagrange construyen el polinomio que pasa por los 3 nodos (grado 2) -> deben dar p(k) exacto
comprobar("Apartado 3", "my_vandermonde", my_vandermonde(x, y, k), p_exacta, tol=1e-14)
comprobar("Apartado 3", "my_lagrange", my_lagrange(x, y, k), p_exacta, tol=1e-14)

# ============================================================
# APARTADO 4: ECUACIÓN NO LINEAL
# Ecuación f(x) = x^2 - 4 = 0 con raíz exacta positiva conocida (comprobable a mano): x = 2.
# El intervalo [0, 3] cumple Bolzano.
# ============================================================
titulo("Apartado 4 · Ecuación no lineal  (raíz exacta de f(x) = x^2 - 4 = 0 es x = 2)")

f = lambda x: x**2 - 4.0                            # función no lineal (dato)
x_N = 3.0                                           # Punto inicial para Newton-Raphson (dato)
x_B = (0.0, 3.0)                                    # Intervalo para Bisección (dato)
x_exacta = 2.0                                      # raíz exacta positiva
tol_metodo = 1e-15                                  # tolerancia que se le pide al método (por defecto es 1e-12)

# La bisección se para cuando el intervalo es menor que su tolerancia: con la de por defecto (1e-12)
# el error queda en ~1e-13. Para exigir 1e-14 hay que pedirle al método una tolerancia menor.
comprobar("Apartado 4", "my_bisection", my_bisection(f, x_B[0], x_B[1], tol=tol_metodo)[0], x_exacta, tol=1e-14)
comprobar("Apartado 4", "my_newton_raphson", my_newton(f, x_N)[0], x_exacta, tol=1e-14)

# ============================================================
# APARTADO 5: Derivacion Numérica
# Polinomio f(x) = x^2 + x + 1 con derivada exacta f'(x) = 2·x + 1 (comprobable a mano).
# ============================================================
titulo("Apartado 5 · Derivación numérica  (derivada exacta de f(x) = x^2 + x + 1 es f'(x) = 2·x + 1)")

x = np.array([0.0, 2.0, 4.0, 6.0, 8.0])             # abscisas equiespaciadas con dx = 2.0 (dato)
y = x**2 + x + 1.0                                  # ordenadas [1.0, 7.0, 21.0, 43.0, 73.0] (dato)
dy_exacta = 2.0 * x + 1.0                           # derivada exacta

comprobar("Apartado 5", "my_derivada", my_derivada(x, y), dy_exacta, tol=1e-14)

# ============================================================
# APARTADO 6: Integración numérica
# Polinomio f(x) = 2·x + 1 en [0,3] con integral exacta 12 (comprobable a mano).
# Polinomio g(x) = 4·x^3 en [0,2] con integral exacta 16 (comprobable a mano).
# Para Trapecio usaremos n = 3 y para Simpson n = 4 (número par de subintervalos).
# Trapecio es exacto hasta grado 1 (rectas), por eso solo se prueba con la lineal;
# Simpson es exacto hasta grado 3, por eso se prueba con las dos.
# ============================================================
titulo("Apartado 6 · Integración numérica  (∫ 2x+1 en [0,3] = 12  y  ∫ 4x^3 en [0,2] = 16)")

f = lambda x: 2.0 * x + 1.0                          # función lineal (dato)
g = lambda x: 4.0 * x**3                             # función cúbica (dato)
f_exacta = 12.0                                      # integral exacta de f(x) en [0,3]
g_exacta = 16.0                                      # integral exacta de g(x) en [0,2]

comprobar("Apartado 6", "my_trapecio (lineal)", my_trapecio(f, 0.0, 3.0, 3), f_exacta, tol=1e-14)
comprobar("Apartado 6", "my_simpson (lineal)", my_simpson(f, 0.0, 3.0, 4), f_exacta, tol=1e-14)
comprobar("Apartado 6", "my_simpson (cúbica)", my_simpson(g, 0.0, 2.0, 4), g_exacta, tol=1e-14)

# ============================================================
# APARTADO 7: INTEGRAL ACUMULADA
# Función lineal f(x) = 2·x + 1 en [0, 3], cuya primitiva es F(x) = x^2 + x (comprobable a mano).
# Al ser lineal, la regla del trapecio acumulada da los valores exactos [0, 2, 6, 12].
# ============================================================
titulo("Apartado 7 · Integral acumulada  (∫_0^x (2t + 1) dt = x^2 + x)")

x = np.array([0.0, 1.0, 2.0, 3.0])                 # abscisas (dato)
y = 2.0 * x + 1.0                                  # ordenadas: [1, 3, 5, 7] (dato)
I_exacta = x**2 + x                                # integral acumulada exacta: [0, 2, 6, 12]

comprobar("Apartado 7", "my_trapecio_acumulado", my_trapecio_acumulado(x, y), I_exacta, tol=1e-14)
