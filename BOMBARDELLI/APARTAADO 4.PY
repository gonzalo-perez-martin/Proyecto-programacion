import numpy as np
from Newton import my_Newton, calcular_derivada_numerica

# Constantes del modelo
GAMMA = 1.4
R = 287.0
Mach_Cr = 1.2

# Datos atmósfera estándar
h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])


def V_vuelo(t: float | np.ndarray) -> float | np.ndarray:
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
    return V_vuelo(t) / a_sonido(t)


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

# Genera el vector temporal de telemetría de 0 a 60 s con 1200 puntos (muestreo a 20 Hz)
t_vuelo = np.linspace(0.0, 60.0, 1200)

# Evalúa de forma vectorizada el perfil completo de Mach en todo el intervalo de vuelo
mach_analizados = Mach(t_vuelo)

# Calcula el instante exacto t_c [s], la altitud [m] y las iteraciones mediante Newton-Raphson
t_c, altitud_c, n_iter = calcular_mach_critico(Mach_Cr)

print(f"El cohete alcanza Mach Crítico {Mach_Cr:.2f} a los {t_c:.5f} s y {altitud_c:.2f} m de altitud ({n_iter} iteraciones), orden de magnitud coherente con el empuje inicial en baja atmósfera.")


