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
