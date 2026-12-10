"""
physics.py
Modelos físicos y datos del cohete sonda AeroPy-I.

Cada apartado calcula sus resultados con las implementaciones propias de mathematics.py. Salvo el uso de np.interp para la interpolación de tablas atmosféricas por estabilidad y usos específicos del apartado 3 (se explican allí).
Las comparaciones con NumPy/SciPy y con cálculos a mano están en verify_math.py y verify_physics.py

Contenido:
    Apartado 1: Balance de masas (Sistema lineal)
    Apartado 2: Calibración del motor (Regresión lineal)
    Apartado 3: Perfil atmosférico (Interpolación 1D)
    Apartado 4: Régimen transónico (Ecuación no lineal)
    Apartado 5: Acelerómetro virtual (Derivación numérica)
    Apartado 6: Altitud apogeo (Integración numérica)
OPCIONALES:
    Apartado 7: Presión dinamica y Max-Q (Interpolación 1D, Derivación numérica y búsqueda de raíces)
    Apartado 8: Calentamiento aerodinámico de la punta (temperatura de estancamiento)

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

def balance_masas():
    """
    Determina la fuerza en cada uno de los apoyos del cohete antes del despegue,
    resolviendo el sistema lineal  matriz_estatica · x = vector_cargas  con my_gauss.
    """
    reacciones = my_gauss(matriz_estatica.copy(), vector_cargas.copy())   # implementación propia

    print(f"Apartado 1: Las reacciones en los apoyos son Soporte 1 = {reacciones[0]:.2f} N, "
          f"Soporte 2 = {reacciones[1]:.2f} N y Soporte 3 = {reacciones[2]:.2f} N "
          f"(suma = {reacciones.sum():.2f} N, igual al peso total).")

    etiquetas = ["Soporte 1", "Soporte 2", "Soporte 3"]     # nombres de los apoyos

    return {
        "titulo": "Apartado 1: Balance de masas",
        "xlabel": "Apoyos de la plataforma",
        "ylabel": "Fuerza de reacción [N]",
        "curvas": [],
        "barras": (etiquetas, reacciones),
        "texto":  f"Soporte 1 = {reacciones[0]:.2f} N\nSoporte 2 = {reacciones[1]:.2f} N\nSoporte 3 = {reacciones[2]:.2f} N",
    }

# ============================================================
# APARTADO 2: Calibración del motor (Regresión lineal)
# ============================================================

def calibracion_motor():
    """Recta de calibración F(V) = b1·V + b0 del sensor piezoeléctrico
    por mínimos cuadrados con my_regresion."""
    b1, b0 = my_regresion(voltaje_sensor, fuerza_real)          # implementación propia

    V_plot = np.linspace(voltaje_sensor.min(), voltaje_sensor.max(), 200)

    print(f"Apartado 2: La recta de calibración es F(V) = {b1:.4f}·V {b0:+.4f} kN: "
          f"cada voltio del sensor equivale a {b1:.2f} kN de empuje.")

    return {
        "titulo": "Apartado 2: Calibración del motor",
        "xlabel": "Voltaje [V]",
        "ylabel": "Empuje [kN]",
        "curvas": [(voltaje_sensor, fuerza_real, "ro", "Datos de calibración"),
                   (V_plot, b1 * V_plot + b0, "k--", f"F = {b1:.3f}·V {b0:+.3f}")],
        "barras": None,
        "texto": f"b1 = {b1:.4f} kN/V\nb0 = {b0:.4f} kN",
    }

# ============================================================
# APARTADO 3: Perfil Atmosférico (Interpolación 1D)
# ============================================================

def altitud_aprox(t):
    """Altitud aproximada del cohete h(t) = 300·t [m]."""
    return 300.0 * t


def temperatura_ambiente():
    """Temperatura ambiente T(t) a lo largo de t_vuelo, con h(t) = 300·t.
    Se usa interpolación lineal a trozos porque es estable: no oscila entre nodos y,
    fuera de la tabla, mantiene el último valor (estratosfera isoterma).
    En la gráfica se añade el polinomio de Lagrange para ver el fenómeno de Runge;
    la comparación numérica está en verify_physics.py."""
    h_teorica = altitud_aprox(t_vuelo)                         # altitud [m]
    T_vuelo   = np_interpolacion(h_atm, T_atm, h_teorica)      # temperatura [K]
    t_fuera   = h_atm[-1] / 300.0                              # instante en que se sale de la tabla

    # Polinomio de Lagrange (solo para la gráfica): se dibuja dentro de la tabla,
    # porque fuera se dispara (extrapolación). Se trabaja en km para evitar números enormes.
    dentro    = t_vuelo <= t_fuera
    T_lagr    = my_lagrange(h_atm / 1000.0, T_atm, h_teorica[dentro] / 1000.0)

    print(f"Apartado 3: La temperatura cae desde {T_vuelo[0]:.2f} K en el despegue hasta "
          f"{np.min(T_vuelo):.2f} K. A partir de t = {t_fuera:.1f} s el cohete supera los "
          f"{h_atm[-1]/1000:.0f} km de la tabla y se supone estratosfera isoterma.")

    return {
        "titulo": "Apartado 3: Temperatura ambiente T(t)",
        "xlabel": "Tiempo [s]",
        "ylabel": "Temperatura [K]",
        "curvas": [(t_vuelo, T_vuelo, "k-", "Interpolación lineal a trozos"),
                   (t_vuelo[dentro], T_lagr, "--", "Polinomio de Lagrange (grado 7)"),
                   (h_atm / 300.0, T_atm, "ro", "Nodos de la tabla")],
        "barras": None,
        "texto": f"T(0) = {T_vuelo[0]:.2f} K\nT mín = {np.min(T_vuelo):.2f} K\nFuera de tabla: t > {t_fuera:.1f} s",
    }

# ============================================================
# APARTADO 4: Búsqueda del Régimen Transónico (Ecuación No Lineal)
# ============================================================

GAMMA = 1.4      # [-]
R = 287.0        # [J/(kg·K)]
MACH_CR = 1.2    # [-]


def velocidad(t):
    """Velocidad del cohete v(t) [m/s] (el mismo perfil que genera v_vuelo)."""
    return 800 * np.sin(np.pi * t / 60) * np.exp(-0.02 * t)


def temperatura(t):
    """Temperatura T(t) [K] con la altitud del apartado 3, h(t) = 300·t."""
    return np_interpolacion(h_atm, T_atm, altitud_aprox(t))


def velocidad_sonido(t):
    """Velocidad del sonido a(t) = sqrt(γ·R·T(t)) [m/s]."""
    return np.sqrt(GAMMA * R * temperatura(t))


def mach(t):
    """Número de Mach M(t) = v(t) / a(t) [-]."""
    return velocidad(t) / velocidad_sonido(t)


def regimen_transonico(mach_cr=MACH_CR):
    """Instante t_c en el que el cohete alcanza el Mach crítico durante el ascenso,
    resolviendo M(t) - mach_cr = 0 con my_newton."""
    mach_vuelo = mach(t_vuelo)
    i_max = np.argmax(mach_vuelo)
    t_mach_max = t_vuelo[i_max]                       # fin de la rama ascendente
    if mach_vuelo[i_max] < mach_cr:
        print(f"Apartado 4: El cohete no alcanza Mach {mach_cr:.2f} (máximo {mach_vuelo[i_max]:.3f}).")
        return {"titulo": "Apartado 4: Régimen transónico", "xlabel": "Tiempo [s]",
                "ylabel": "Número de Mach [-]", "barras": None,
                "curvas": [(t_vuelo, mach_vuelo, "-", "M(t)"),
                           (t_vuelo, np.full_like(t_vuelo, mach_cr), "--", f"M = {mach_cr:.2f}")],
                "texto": f"No se alcanza M = {mach_cr:.2f}\nM_max = {mach_vuelo[i_max]:.3f}"}

    f = lambda t: float(mach(t)) - mach_cr            # ecuación a resolver: f(t) = 0

    t_c, _, it_newton = my_newton(f, 10.0)            # implementación propia (t0 = 10 s, rama de subida)
    h_c = altitud_aprox(t_c)                          # altitud con h = 300·t

    print(f"Apartado 4: El cohete alcanza Mach {mach_cr} a los {t_c:.4f} s, a una altitud de "
          f"{h_c:.1f} m (Newton converge en {it_newton} iteraciones). "
          f"El Mach máximo es {mach_vuelo[i_max]:.3f} a los {t_mach_max:.2f} s.")

    return {
        "titulo": "Apartado 4: Régimen transónico",
        "xlabel": "Tiempo [s]",
        "ylabel": "Número de Mach [-]",
        "curvas": [(t_vuelo, mach_vuelo, "-", "M(t)"),
                   (t_vuelo, np.full_like(t_vuelo, mach_cr), "--", f"M = {mach_cr}"),
                   ([t_c], [mach_cr], "o", f"t_c = {t_c:.2f} s")],
        "barras": None,
        "texto": f"t_c = {t_c:.4f} s\nh_c = {h_c:.1f} m\nNewton: {it_newton} it.",
    }

# ============================================================
# APARTADO 5: Acelerómetro Virtual (Derivación Numérica)
# ============================================================

def aceleracion_longitudinal(t, v):
    """Aceleración longitudinal del cohete a_long(t) = dv/dt [m/s²].
    t: vector de tiempos [s]
    v: vector de velocidades de telemetría [m/s]"""
    return np.array(my_derivada(t, v))


def acelerometro_virtual():
    """Calcula a_long(t) con diferencias finitas de 2º orden (my_derivada)."""
    a_long = aceleracion_longitudinal(t_vuelo, v_vuelo)    # implementación propia
    a_max = np.max(a_long)

    print(f"Apartado 5: La aceleración longitudinal inicial es {a_long[0]:.2f} m/s² "
          f"y la máxima es {a_max:.2f} m/s² ({a_max/9.81:.2f} g).")

    return {
        "titulo": "Apartado 5: Acelerómetro virtual",
        "xlabel": "Tiempo [s]",
        "ylabel": "Aceleración [m/s²]",
        "curvas": [(t_vuelo, a_long, "-", "a_long(t)")],
        "barras": None,
        "texto": f"a(0) = {a_long[0]:.2f} m/s²\na_max = {a_max:.2f} m/s²",
    }

# ============================================================
# APARTADO 6: Altitud apogeo (Integración numérica)
# ============================================================

def altitud_apogeo():
    """
    Calcula la altitud total alcanzada a los 60 s integrando la velocidad con la
    regla del trapecio propia (my_trapecio), con los mismos 1199 subintervalos que t_vuelo:
        h_total = ∫ v(t) dt   (de 0 a 60 s)
    """
    n = len(t_vuelo) - 1                                # 1200 nodos -> 1199 subintervalos
    h_total = my_trapecio(velocidad, 0, 60, n)          # implementación propia

    print(f"Apartado 6: La altitud total alcanzada a los 60 s (apogeo) es de {h_total:.2f} m "
          f"({h_total/1000:.3f} km).")

    return {
        "titulo": "Apartado 6: Altitud apogeo",
        "xlabel": "Tiempo [s]",
        "ylabel": "Velocidad [m/s]",
        "curvas": [(t_vuelo, v_vuelo, "-", "v(t)")],
        "barras": None,
        "texto":  f"h total = {h_total:.2f} m",
    }

# ============================================================
# APARTADO 7: Presión dinámica y Max-Q
# ============================================================

def presion_dinamica_max_q():
    """
    Calcula la presión dinámica q(t) = ½·γ·P·M² con la altitud integrada h_real(t) = ∫ v dt
    y la compara con el modelo lineal h(t) = 300·t del Apartado 3.
    Localizamos el Max-Q imponiendo dq/dt = 0 en el ascenso (my_derivada + my_bisection).
    """
    # 1. Trayectoria integrada (h_real) y modelo lineal (h_lineal)
    h_real   = np.array(my_trapecio_acumulado(t_vuelo, v_vuelo))      # implementación propia
    h_lineal = altitud_aprox(t_vuelo)

    # 2. Presión dinámica con altitud integrada y con modelo lineal
    P_real = np_interpolacion(h_atm, P_atm, h_real)
    T_real = np_interpolacion(h_atm, T_atm, h_real)
    q_real = 0.5 * GAMMA * P_real * (v_vuelo / np.sqrt(GAMMA * R * T_real)) ** 2

    P_lin  = np_interpolacion(h_atm, P_atm, h_lineal)
    T_lin  = np_interpolacion(h_atm, T_atm, h_lineal)
    q_lin  = 0.5 * GAMMA * P_lin * (v_vuelo / np.sqrt(GAMMA * R * T_lin)) ** 2

    # 3. Max-Q: raíz de dq/dt = 0 en [5, 25] s
    dq_dt = np.array(my_derivada(t_vuelo, q_real))                                   # implementación propia
    t_max_q, _, _ = my_bisection(lambda t: float(np_interpolacion(t_vuelo, dq_dt, t)), 5.0, 25.0)
    q_max   = float(np_interpolacion(t_vuelo, q_real, t_max_q))
    h_max_q = float(np_interpolacion(t_vuelo, h_real, t_max_q))

    print(f"Apartado 7: Con la altitud integrada, el pico Max-Q es de "
          f"{q_max/1e3:.2f} kPa en t = {t_max_q:.3f} s (h = {h_max_q/1e3:.2f} km), "
          f"frente a {np.max(q_lin)/1e3:.2f} kPa con el modelo lineal h = 300·t.")

    return {
        "titulo": "Apartado 7: Presión dinámica máxima (Max-Q)",
        "xlabel": "Tiempo [s]",
        "ylabel": "Presión dinámica [kPa]",
        "curvas": [
            (t_vuelo, q_real / 1e3, "-", "q(t) — Altitud integrada"),
            (t_vuelo, q_lin / 1e3, "--", "q(t) — Modelo lineal h = 300·t"),
            ([t_max_q], [q_max / 1e3], "r*", f"Max-Q = {q_max/1e3:.2f} kPa ({t_max_q:.2f} s)"),
        ],
        "barras": None,
        "texto": f"Max-Q = {q_max/1e3:.2f} kPa\nt = {t_max_q:.2f} s | h = {h_max_q/1e3:.2f} km",
        "t_max_q": t_max_q,
    }

# ============================================================
# APARTADO 8: Calentamiento aerodinámico de la punta (temperatura de estancamiento)
# ============================================================

def temperatura_estancamiento(t):
    """Temperatura de estancamiento en la punta del cohete [K]:
    T0 = T·(1 + (gamma-1)/2·M²). Es la temperatura que alcanza el aire al frenarse
    por completo contra la punta. Usa T(t) del apartado 3 y M(t) del apartado 4."""
    return temperatura(t) * (1 + (GAMMA - 1) / 2 * mach(t) ** 2)


def temperatura_estancamiento_punta():
    """Calentamiento aerodinámico: compara la temperatura del aire exterior con la de la
    punta del cohete a lo largo del vuelo y localiza el instante de máximo calentamiento."""
    T_aire  = temperatura(t_vuelo) - 273.15                  # aire exterior [°C]
    T_punta = temperatura_estancamiento(t_vuelo) - 273.15    # punta del cohete [°C]

    i_max   = np.argmax(T_punta)                             # instante de máximo calentamiento
    t_max   = t_vuelo[i_max]
    T_max   = T_punta[i_max]
    T_fuera = T_aire[i_max]
    M_max   = mach(t_max)

    print(f"Apartado 8: La punta del cohete alcanza su temperatura máxima de {T_max:.1f} °C "
          f"a los {t_max:.2f} s (Mach {M_max:.2f}), mientras el aire exterior está a "
          f"{T_fuera:.1f} °C: el frenado del aire contra la punta la calienta "
          f"{T_max - T_fuera:.1f} °C por encima del ambiente.")

    return {
        "titulo": "Apartado 8: Calentamiento aerodinámico de la punta",
        "xlabel": "Tiempo [s]",
        "ylabel": "Temperatura [°C]",
        "curvas": [(t_vuelo, T_punta, "-", "Punta del cohete T₀(t)"),
                   (t_vuelo, T_aire, "--", "Aire exterior T(t)"),
                   ([t_max], [T_max], "o", f"Máximo: {T_max:.1f} °C")],
        "barras": None,
        "texto": (f"T punta máx = {T_max:.1f} °C\n"
                  f"t = {t_max:.2f} s (M = {M_max:.2f})\n"
                  f"T aire      = {T_fuera:.1f} °C\n"
                  f"Diferencia  = {T_max - T_fuera:.1f} °C"),
    }
