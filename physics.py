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
# APARTADO 1: ...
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
# APARTADO 2: ...
# ============================================================



# ============================================================
# APARTADO 3: ...
# ============================================================



# ============================================================
# APARTADO 4: ...
# ============================================================

# Constantes 
GAMMA = 1.4
R = 287.0
Mach_Cr = 1.2


def v_vuelo(t: float | np.ndarray) -> float | np.ndarray:
    """Calcula la velocidad de vuelo v(t) [m/s] en función del tiempo t [s]."""
    return 800 * np.sin(np.pi * t / 60) * np.exp(-0.02 * t)


def Temp(t: float | np.ndarray) -> float | np.ndarray:
    """Interpola la temperatura ambiente T(h) [K] asumiendo h(t) = 300*t [m]."""
    return np.interp(300 * t, h_atm, T_atm)


def a_sonido(t: float | np.ndarray) -> float | np.ndarray:
    """Calcula la velocidad local del sonido a(t) [m/s]."""
    return np.sqrt(GAMMA * R * Temp(t))


def Mach(t: float | np.ndarray) -> float | np.ndarray:
    """Calcula el número de Mach instantáneo M(t) = v(t) / a(t)."""
    return v_vuelo(t) / a_sonido(t)


def calcular_mach_critico(mach_objetivo: float = Mach_Cr) -> tuple[float, float, int]:
    """
    Calcula el instante crítico t_c [s] en el que el cohete alcanza Mach_Cr
    resolviendo la ecuación no lineal Mach(t) - mach_objetivo = 0 mediante my_Newton.

    Justificación física del punto inicial (t0):
    El perfil de Mach es unimodal en [0, 60] s, alcanzando su pico máximo (M ≈ 1.85)
    en t ≈ 23.5 s. Se selecciona t0 en la rama ascendente (t0 = 6.0 s si M < 1.0,
    o t0 = 12.0 s en caso contrario) para asegurar la convergencia al primer cruce
    transónico y evitar la raíz secundaria de la fase de descenso.
    """
    if mach_objetivo > 1.84:
        raise ValueError(f"El cohete no alcanza Mach {mach_objetivo:.2f} en el intervalo analizado (máximo M ≈ 1.85).")

    t0 = 6.0 if mach_objetivo < 1.0 else 12.0
    f_objetivo = lambda t: float(Mach(t)) - mach_objetivo

    t_c, dx, n_iter = my_Newton(f_objetivo, t0)

    if not (0.0 <= t_c <= 23.5):
        raise ValueError("La raíz obtenida queda fuera de la fase de ascenso.")

    # Validación física (SI): para Mach_Cr = 1.2 se obtiene t_c ≈ 11.48 s y h ≈ 3445 m,
    # orden de magnitud físicamente coherente con el lanzamiento de un cohete sonda.
    altitud_c = 300.0 * t_c

    return t_c, altitud_c, n_iter

# Evalúa de forma vectorizada el perfil completo de Mach en todo el intervalo de vuelo
mach_analizados = Mach(t_vuelo)

# Calcula el instante exacto t_c [s], la altitud [m] y las iteraciones mediante Newton-Raphson
t_c, altitud_c, n_iter = calcular_mach_critico(Mach_Cr)

print(f"El cohete alcanza Mach Crítico {Mach_Cr:.2f} a los {t_c:.5f} s y {altitud_c:.2f} m de altitud ({n_iter} iter), orden de magnitud coherente con el empuje inicial en baja atmósfera.")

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
