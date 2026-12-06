"""
offline.py
Cálculo OFFLINE: se calculan aquí TODOS los resultados y se guardan en resultados.pkl.
Así la GUI no calcula nada mientras se mueven los sliders: solo consulta lo guardado.

Ejecutar una vez:   python offline.py
(volver a ejecutarlo si se cambia physics.py o mathematics.py)
"""
import io
import os
import pickle
import contextlib
import numpy as np
import physics as ph
from mathematics import my_trapecio_acumulado

ARCHIVO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados.pkl")


def precalcular():
    # 1. Los 8 apartados (guardamos también lo que imprimen, para mostrarlo en main.py)
    texto = io.StringIO()
    with contextlib.redirect_stdout(texto):
        resultados = {1: ph.apartado1(), 2: ph.apartado2(), 3: ph.apartado3(), 4: ph.apartado4(),
                      5: ph.apartado5(), 6: ph.apartado6(), 7: ph.apartado7(), 8: ph.apartado8()}

    # 2. Apartado 4 para cada valor del slider de Mach: 0.80, 0.81, ..., 2.50
    #    La curva M(t) es la misma para todos los Mach: se guarda UNA vez y en cada
    #    Mach solo se guarda lo que cambia (el punto t_c y el texto de resultados).
    curva_M = resultados[4]["curvas"][0]
    tabla_mach = {}
    with contextlib.redirect_stdout(io.StringIO()):           # sin imprimir 171 veces
        for i in range(80, 251):
            datos = ph.apartado4(i / 100)
            punto_tc = [c for c in datos["curvas"] if np.size(c[0]) == 1]   # bola en t_c (si existe)
            datos["curvas"] = [curva_M] + punto_tc
            tabla_mach[i / 100] = datos

    # 3. Apartado 6: altura en cada instante, para el cursor de tiempo
    resultados[6]["h_acumulada"] = my_trapecio_acumulado(ph.t_vuelo, ph.v_vuelo)

    # 4. Guardar todo en el archivo
    with open(ARCHIVO, "wb") as f:
        pickle.dump((resultados, tabla_mach, texto.getvalue()), f)


if __name__ == "__main__":
    precalcular()
    print("Resultados guardados en resultados.pkl")
