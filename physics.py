"""
physics.py
Modelos físicos y datos del cohete sonda AeroPy-I.

Contenido:
  Datos de partida
    Apartado 1: Balance de masas (Sistema lineal)
    Apartado 2: Calibración del motor (Regresión lineal)
    Apartado 3: Perfil atmosférico (Interpolación 1D)
    Apartado 4: Régimen transónico (Ecuación no lineal)
    Apartado 5: Acelerómetro virtual (Derivación numérica)
    Apartado 6: Altitud apogeo (Integración numérica) 
"""
import numpy as np
from mathematics import *


# ============================================================
# DATOS DE PARTIDA
# ============================================================

# 1. Calibración del sensor principal de empuje (Voltaje [V] vs Fuerza [kN])
voltaje_sensor = np.array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real    = np.array([0.0, 15.2, 31.0, 48.5, 65.3])

# 2. Reacciones en la plataforma de lanzamiento (Coordenadas apoyos y pesos)
# Matriz de geometría estática (distancias en m) para el balance de masas
matriz_estatica = np.array([
    [ 1.0, 1.0,  1.0],      # Suma de fuerzas Z
    [ 0.0, 1.5, -1.5],      # Momentos en X
    [-2.0, 1.0,  1.0]       # Momentos en Y
])
vector_cargas = np.array([25000.0, 1500.0, -800.0])     # [N, Nm, Nm]

# 3. Datos de Atmósfera Estándar (Altitud [m], Temperatura [K], Presión [Pa])
h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])
P_atm = np.array([101325, 79501, 61660, 47217, 35651, 26499, 19399, 14170])

# 4. Telemetría de vuelo: Tiempo [s] y Velocidad [m/s]
t_vuelo = np.linspace(0, 60, 1200)      # Muestreo a 20 Hz
# (Perfil simulado de velocidad de un cohete)
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)



# ============================================================
# APARTADO 1: Balance de masas (Sistema lineal)
# ============================================================

def apartado1()
    """ 
    Determina la fuerza en cada uno de los apoyos del cohete antes del despegue,
    resolviendo el sistema lineal:
       matriz_estática*x = vector_cargas
    """
    reacciones = Gauss(matriz_estatica,vector_cargas)                    # Solucion principal (Numpy)
    r_propia = my_Gauss(matriz_estatica.copy(),vector_cargas.copy())     # Comprobación: implementación propia
    r_lu = LU(matriz_estatica,vector_cargas)                             # Comprobación: factorización LU (SciPy)
  
    diff_propia = np.max(np.abs(r_propia-reacciones)
    diff_lu = np.max(np.abs(r_lu-reacciones)
                     
    print(f"Apartado 1: Las reacciones en los apoyos son R1 = {reacciones[0]:.2f} N, "
          f"R2 = {reacciones[1]:.2f} N y R3 = {reacciones[2]:.2f} N. "
          f"Con my_Gauss la diferencia máxima es de {diff_propia:.2e} N y con LU de "
          f"{diff_lu:.2e} N, lo que confirma la exactitud de la solución.")
    return {
      "titulo": "Apartado 1: Balance de masas",
      "xlabel": "Apoyos de la plataforma",
      "ylabel": "Fuerza de reacción [N]",
      "curvas": []
      "barras": (etiquetas, reacciones),
      "texto":  f"R1 = {reacciones[0]:.2f} N\nR2 = {reacciones[1]:.2f} N\nR3 = {reacciones[2]:.2f} N",

# ============================================================
# APARTADO 2: Calibración del motor (Regresión lineal)
# ============================================================

Dados dos vectores voltaje_sensor y fuerza_real, estos ven representados en la gráfica como 5 puntos no alineados. Nuestra labor será hallar la recta de mínimos
cuadrados (mínima distancia a los puntos) con un error de ||f(x*) - b||min, donde f(x*) es la solución aproximada por mínimos cuadrados y b es la solución real
fuera del subespacio Imagen.

def my_regression (v: ndarray , f: ndarray):


Definimos los vectores como números decimales:

    v = array(v, dtype=float)
    f = array(f, dtype=float)


Establecemos que los vectores deben ser unidimensionales, pertenecientes a cada eje cartesiano, y deben haber al menos dos puntos, pues con uno solo hay infinitas
soluciones al haber infinitas rectas que rotan sobre un punto. Además, lo ideal es hallar más de dos puntos, pues al haber únicamente dos puntos la regresión sería
innecesaria. Si son más de dos puntos, lo ideal es que estén desalineados, para que se produzca un mínimo error y sea conveniente la utilización de la regresión
lineal.

    if v.ndim != 1 or f.ndim != 1 or len(v) != len(f):
        raise ValueError("Los vectores deben ser unidimensionales")
    if len(v) < 2:
        raise ValueError("Se necesitan al menos dos puntos")


Hallamos la media de los voltajes y las fuerzas proporcionadas para su posterior uso en las fórmulas de regresión lineal.
  
    vm = v.mean()
    fm = f.mean()

La primera fórmula de regresión lineal será su pendiente, que será de la forma: b1 = sum[(vi - vm)(fi - fm)] / (vi - vm) ** 2. En este caso, hemos separado el
denominador del numerador para una mayor comodidad a la hora de programar. Hablando de física, b1 es la variación de la fuerza estimada respecto a la variación
del voltaje:
    
den_b1 = ((v - vm) ** 2).sum()
  
Este no puede ser igual a 0, para evitar una discontinuidad k / 0 :

if den_b1 == 0:
        raise ValueError("Los valores de x deben ser distintos")

Finalmente, aplicamos la fórmula:

    b1 = ((v - vm) * (f - fm)).sum() / den_b1


La segunda fórmula de regresión lineal corresponde al término independiente b0. Esta corresponderá a la fuerza estimada cuando el voltaje es 0:   

b0 = fm - b1 * vm

Finalmente, la función devolverá los valores de b1 y b0:

    return b1, b0

Ahora, para su puesta en práctica, con los datos proporcionados:

voltaje_sensor = array([0.0, 1.25, 2.45, 3.80, 5.10])
fuerza_real = array([0.0, 15.2, 31.0, 48.5, 65.3])

m, c = my_regression (voltaje_sensor, fuerza_real)
print(f"Recta de ajuste: y = {m}x + {c}")

# ============================================================
# APARTADO 3: Perfil Atmosférico (Interpolación 1D)
# ============================================================

def altitud_aprox(t):
    """Altitud aproximada del cohete h(t) = 300·t [m] (hipótesis del enunciado)."""
    return 300.0 * t


def apartado3():
    """Temperatura ambiente T(t) a lo largo de t_vuelo, con h(t) = 300·t.
    Se usa np.interp (lineal a trozos) porque es estable: no oscila entre nodos y,
    fuera de la tabla, mantiene el último valor en vez de dispararse.
    Se compara con el polinomio global de grado 7 (my_vandermonde y my_lagrange):
      - ambos coinciden entre sí (teorema de unicidad del polinomio interpolador),
      - dentro de la tabla oscila ligeramente (fenómeno de Runge),
      - fuera de la tabla (h > 14 km) extrapola y da valores sin sentido físico."""
    h_teorica = altitud_aprox(t_vuelo)                         # altitud [m]
    T_vuelo   = np.interp(h_teorica, h_atm, T_atm)             # temperatura [K]

    # Comprobación: polinomio global de grado 7 (implementaciones propias)
    T_vandermonde = my_vandermonde(h_atm, T_atm, h_teorica)
    T_lagrange    = my_lagrange(h_atm, T_atm, h_teorica)

    dentro = h_teorica <= h_atm[-1]                            # instantes con h dentro de la tabla
    diff_propias = np.max(np.abs(T_vandermonde - T_lagrange))
    diff_runge   = np.max(np.abs(T_lagrange[dentro] - T_vuelo[dentro]))
    diff_extrap  = np.max(np.abs(T_lagrange[~dentro] - T_vuelo[~dentro]))
    t_fuera = h_atm[-1] / 300.0                                # instante en que se sale de la tabla

    print(f"Apartado 3: La temperatura cae desde {T_vuelo[0]:.2f} K en el despegue hasta "
          f"{np.min(T_vuelo):.2f} K. A partir de t = {t_fuera:.1f} s el cohete supera los "
          f"{h_atm[-1]/1000:.0f} km de la tabla y se supone estratosfera isoterma. "
          f"my_vandermonde y my_lagrange coinciden con una diferencia de {diff_propias:.2e} K "
          f"(unicidad del polinomio). Dentro de la tabla el polinomio de grado 7 se separa hasta "
          f"{diff_runge:.2f} K de np.interp (Runge), y fuera de ella hasta {diff_extrap:.1f} K "
          f"(extrapolación), lo que justifica usar interpolación lineal a trozos.")

    return {
        "titulo": "Apartado 3: Temperatura ambiente T(t)",
        "xlabel": "Tiempo [s]",
        "ylabel": "Temperatura [K]",
        "curvas": [(t_vuelo, T_vuelo, "k-", "np.interp (lineal a trozos)"),
                   (t_vuelo[dentro], T_lagrange[dentro], "b--", "Polinomio grado 7 (Lagrange)"),
                   (h_atm / 300.0, T_atm, "ro", "Nodos de la tabla")],
        "barras": None,
        "texto": f"Runge (dentro): {diff_runge:.2f} K\nExtrapolación (fuera): {diff_extrap:.1f} K",
    }

# ============================================================
# APARTADO 4: Búsqueda del Régimen Transónico (Ecuación No Lineal)
# ============================================================

GAMMA = 1.4      # [-]
R = 287.0        # [J/(kg·K)]
MACH_CR = 1.2    # [-]

# Altitud del cohete integrando la velocidad (trapecio acumulado) [m]
h_vuelo = cumulative_trapezoid(v_vuelo, t_vuelo, initial=0)


def velocidad(t):
    """Velocidad del cohete v(t) [m/s]."""
    return 800 * np.sin(np.pi * t / 60) * np.exp(-0.02 * t)


def temperatura(t):
    """Temperatura T(t) [K]: altitud h(t) de la telemetría → interpolación en la atmósfera estándar."""
    h = np.interp(t, t_vuelo, h_vuelo)
    return np.interp(h, h_atm, T_atm)


def velocidad_sonido(t):
    """Velocidad del sonido a(t) = sqrt(γ·R·T(t)) [m/s]."""
    return np.sqrt(GAMMA * R * temperatura(t))


def mach(t):
    """Número de Mach M(t) = v(t) / a(t) [-]."""
    return velocidad(t) / velocidad_sonido(t)


def apartado4():
    """Instante t_c en el que el cohete alcanza Mach 1.2 durante el ascenso,
    resolviendo M(t) - 1.2 = 0 con Newton y Bisección (propios y SciPy)."""
    mach_vuelo = mach(t_vuelo)
    i_max = np.argmax(mach_vuelo) 
    t_mach_max = t_vuelo[i_max]                       # fin de la rama ascendente
    if mach_vuelo[i_max] < MACH_CR:
        raise ValueError(f"El cohete no alcanza Mach {MACH_CR} (máximo {mach_vuelo[i_max]:.2f}).")

    f = lambda t: float(mach(t)) - MACH_CR            # ecuación a resolver: f(t) = 0

    t_newton, _, it_newton = my_Newton(f, 10.0)                  # implementación propia
    t_bisec,  _, it_bisec  = my_Bisection(f, 0.0, t_mach_max)    # implementación propia
    t_sp_newton = sp_Newton(f, 10.0)                             # comprobación: SciPy
    t_sp_bisec  = sp_Bisection(f, 0.0, t_mach_max)               # comprobación: SciPy

    t_c = t_newton
    h_c = np.interp(t_c, t_vuelo, h_vuelo)
    diff = max(abs(t_newton - t_bisec), abs(t_newton - t_sp_newton), abs(t_newton - t_sp_bisec))

    print(f"Apartado 4: El cohete alcanza Mach {MACH_CR} a los {t_c:.4f} s, a una altitud de "
          f"{h_c:.1f} m. Newton converge en {it_newton} iteraciones y Bisección en {it_bisec}; "
          f"la diferencia máxima con SciPy es de {diff:.2e} s, lo que confirma el resultado. "
          f"El Mach máximo es {mach_vuelo[i_max]:.3f} a los {t_mach_max:.2f} s.")

    return {
        "titulo": "Apartado 4: Régimen transónico",
        "xlabel": "Tiempo [s]",
        "ylabel": "Número de Mach [-]",
        "curvas": [(t_vuelo, mach_vuelo, "-", "M(t)"),
                   (t_vuelo, np.full_like(t_vuelo, MACH_CR), "--", f"M = {MACH_CR}"),
                   ([t_c], [MACH_CR], "o", f"t_c = {t_c:.2f} s")],
        "barras": None,
        "texto": f"t_c = {t_c:.4f} s\nh_c = {h_c:.1f} m\nNewton: {it_newton} it.\nBisección: {it_bisec} it.",
    }
# ============================================================
# APARTADO 5: Acelerómetro Virtual (Derivación Numérica)
# ============================================================

def aceleracion_longitudinal(t, v):
    """Aceleración longitudinal del cohete a_long(t) = dv/dt [m/s²].
    t: vector de tiempos [s]
    v: vector de velocidades de telemetría [m/s]"""
    return my_derivada(t, v)


def apartado5():
    """Calcula a_long(t) con diferencias finitas centradas de 2º orden
    y lo compara con np.gradient."""
    a_propia = aceleracion_longitudinal(t_vuelo, v_vuelo)   # implementación propia
    a_numpy  = np_derivada(t_vuelo, v_vuelo)                # comprobación: NumPy

    diff = np.max(np.abs(np.array(a_propia) - a_numpy))
    a_max = np.max(a_numpy)

    print(f"Apartado 5: La aceleración longitudinal inicial es {a_propia[0]:.2f} m/s² "
          f"y la máxima es {a_max:.2f} m/s² ({a_max/9.81:.2f} g). "
          f"La diferencia máxima entre la implementación propia y NumPy es "
          f"{diff:.2e} m/s², lo que confirma que ambas coinciden.")

    return {
        "titulo": "Apartado 5: Acelerómetro virtual",
        "xlabel": "Tiempo [s]",
        "ylabel": "Aceleración [m/s²]",
        "curvas": [(t_vuelo, a_numpy, "-", "a_long(t)")],
        "barras": None,
        "texto": f"a(0) = {a_propia[0]:.2f} m/s²\na_max = {a_max:.2f} m/s²",
    }
# ============================================================
# APARTADO 6: Altitud apogeo (Integración numérica)
# ============================================================

def velocidad(t):
    """Perfil de velocidad del cohete [m/s] (el mismo que genera v_vuelo)."""
    return 800 * np.sin(np.pi * t / 60) * np.exp(-0.02 * t)


def apartado6():

    """
    Calcula la altitud total alcanzada a los 60 s integrando la curva de velocidad
    experimental (v_vuelo) con la regla del trapecio de NumPy:
        h_total = ∫ v(t) dt   (de 0 a 60 s)

    Como comprobación, se compara con:
        - la implementación propia (my_trapecio), con los mismos 1199 subintervalos
        - la regla de Simpson (SciPy), más precisa

    Devuelve:
                diccionario con los datos para la GUI
    """
    h_total = np.trapezoid(v_vuelo, t_vuelo)            # Trapecio de NumPy sobre los datos

    n = len(t_vuelo) - 1                                # 1200 nodos -> 1199 subintervalos
    h_propia  = my_trapecio(velocidad, 0, 60, n)        # Comprobación: implementación propia
    h_simpson = simpson(v_vuelo, x=t_vuelo)             # Comprobación: Simpson (SciPy)

    print(f"Apartado 6: La altitud total alcanzada a los 60 s es de {h_total:.2f} m "
          f"({h_total/1000:.3f} km). Con la implementación propia se obtiene {h_propia:.2f} m, "
          f"idéntico al de NumPy, y con Simpson {h_simpson:.2f} m, una diferencia de "
          f"{abs(h_simpson - h_total):.3f} m, lo que confirma la precisión de la regla del trapecio.")

    return {
        "titulo": "Apartado 6: Altitud apogeo",
        "xlabel": "Tiempo [s]",
        "ylabel": "Velocidad [m/s]",
        "curvas": [(t_vuelo, v_vuelo, "-", "v(t)")],
        "barras": None,
        "texto":  f"h total = {h_total:.2f} m",
    }
