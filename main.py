"""
main.py
Punto de entrada del dashboard de telemetría AeroPy-I.
Carga los resultados calculados offline (offline.py), los muestra y abre la GUI.
"""
import os
import pickle
from precalculo import ARCHIVO, precalcular
from gui import lanzar_dashboard


def main():
    print("=" * 60)
    print("  DASHBOARD DE TELEMETRÍA - COHETE SONDA AeroPy-I")
    print("=" * 60)

    # 1. Si todavía no existe resultados.pkl, se calcula ahora (solo la primera vez)
    if not os.path.exists(ARCHIVO):
        precalcular()

    # 2. Cargar los resultados ya calculados
    with open(ARCHIVO, "rb") as f:
        resultados, tabla_mach, texto = pickle.load(f)
    print(texto, end="")

    print()
    print("=" * 60)
    print("  Abriendo el dashboard...")
    print("=" * 60)

    # 3. Abrir la ventana: los sliders solo consultan resultados ya calculados
    lanzar_dashboard(resultados, tabla_mach)


if __name__ == "__main__":
    main()
