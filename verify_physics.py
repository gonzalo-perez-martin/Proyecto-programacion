"""
physics_verify.py
Validación FÍSICA de los resultados del cohete AeroPy-I obtenidos en physics.py.

La comparación de métodos propios con NumPy/SciPy está en math_verify.py.
Aquí, para cada apartado, se muestra el resultado de physics.py y se justifica en los
comentarios por qué ese resultado es correcto y tiene sentido físico real.

Ejecutar:  python physics_verify.py
"""
import io
import contextlib
import physics as ph


def mostrar(numero, apartado):
    """Ejecuta un apartado de physics.py (sin su print) y muestra su resultado."""
    with contextlib.redirect_stdout(io.StringIO()):
        datos = apartado()
    print()
    print("=" * 70)
    print(f"  {datos['titulo']}")
    print("=" * 70)
    for linea in datos["texto"].split("\n"):
        print(f"   {linea}")


print("=" * 70)
print("  VALIDACIÓN FÍSICA · COHETE SONDA AeroPy-I")
print("=" * 70)


"""
============================================================
APARTADO 1: BALANCE DE MASAS
Resultado: Soporte 1 = 8600 N, Soporte 2 = 8700 N, Soporte 3 = 7700 N
------------------------------------------------------------
- Antes del despegue el cohete está en reposo, así que la plataforma debe sostener
  todo su peso: 8600 + 8700 + 7700 = 25 000 N, que es justo la carga vertical.
  Se cumple el equilibrio de fuerzas.
- Las tres reacciones son positivas: los apoyos empujan hacia arriba. Una reacción
  negativa significaría que un apoyo tira del cohete hacia abajo, imposible en un
  apoyo simple (el cohete se levantaría por ese lado).
- El Soporte 2 carga más que el 3 porque el momento en X es positivo (+1500 N·m):
  1.5·(R2 − R3) = 1500  ->  R2 − R3 = 1000 N.
- El reparto es parecido (34 %, 35 %, 31 %): el centro de masas está cerca del
  centro de la plataforma, como es lógico en un cohete simétrico.
- 25 000 N equivalen a unos 2550 kg (≈ 2.5 t), masa realista para un cohete sonda.
============================================================
"""
mostrar(1, ph.balance_masas)


"""
============================================================
APARTADO 2: CALIBRACIÓN DEL MOTOR
Resultado: F(V) = 12.8562·V − 0.3976 kN
------------------------------------------------------------
- La pendiente es positiva: a más voltaje en el sensor, más empuje. Es lo que se
  espera de un sensor de fuerza.
- La ordenada en el origen es casi nula (−0.40 kN, un 0.6 % del empuje máximo):
  con 0 V el motor está apagado y la fuerza debe ser prácticamente cero. Ese pequeño
  valor es solo el desajuste (offset) del sensor.
- Los puntos están casi perfectamente alineados (R² ≈ 0.9998), así que el modelo
  lineal es adecuado para este sensor.
- El empuje máximo (65.3 kN) es mayor que el peso del cohete (25 kN): T/W ≈ 2.6 > 1,
  por lo que el motor es capaz de levantar el cohete.
============================================================
"""
mostrar(2, ph.calibracion_motor)


"""
============================================================
APARTADO 3: TEMPERATURA AMBIENTE
Resultado: T(0) = 288.15 K, T mín = 216.65 K, fuera de la tabla a partir de t = 46.7 s
------------------------------------------------------------
- Coincide con la Atmósfera Estándar Internacional (ISA): a nivel del mar el aire está
  a 15 °C (288.15 K).
- En la troposfera la temperatura baja 6.5 K por cada km: (275.15 − 288.15)/2 km.
  Por eso la curva desciende en línea recta.
- En la tropopausa (11 km) la temperatura se queda en −56.5 °C (216.65 K) y la
  estratosfera baja es isoterma: por eso la curva se vuelve horizontal y, fuera de la
  tabla (> 14 km), se mantiene ese valor.
- La temperatura nunca sube durante el ascenso, como ocurre en la atmósfera real
  hasta los 20 km.
- El polinomio de Lagrange de la gráfica oscila (fenómeno de Runge) y baja de 216.65 K
  en una zona isoterma: el aire se enfriaría y calentaría sin motivo físico. Por eso
  se usa la interpolación lineal a trozos.
============================================================
"""
mostrar(3, ph.temperatura_ambiente)


"""
============================================================
APARTADO 4: RÉGIMEN TRANSÓNICO (MACH 1.2)
Resultado: t_c = 13.09 s, h_c = 3928 m
------------------------------------------------------------
- La velocidad del sonido a = √(γ·R·T) solo depende de la temperatura. En el suelo
  da √(1.4·287·288.15) ≈ 340 m/s, el valor conocido a nivel del mar.
- Al subir el aire está más frío y el sonido va más lento (≈ 325 m/s a 3.9 km).
  Por eso el Mach crece por dos motivos: el cohete acelera y "a" disminuye.
- En t_c el cohete va a unos 390 m/s = 1.2 × 325 m/s, así que M = 1.2.
- Se alcanza en pleno ascenso, antes del Mach máximo (≈ 1.51 a los 24.4 s).
  Un Mach máximo de 1.5 es un vuelo supersónico moderado, típico de un cohete sonda.
- h_c = 300·13.09 ≈ 3928 m, coherente con la hipótesis h = 300·t del enunciado.
============================================================
"""
mostrar(4, ph.regimen_transonico)


"""
============================================================
APARTADO 5: ACELERÓMETRO VIRTUAL
Resultado: a(0) = 41.89 m/s² (4.27 g)
------------------------------------------------------------
- Al despegar el motor empuja y el cohete gana velocidad: la aceleración inicial es
  positiva y es la máxima del vuelo.
- 4.27 g es una aceleración de unos pocos g, normal en un cohete sonda y soportable
  por la estructura y los instrumentos.
- La aceleración es la pendiente de v(t): vale cero justo cuando la velocidad es
  máxima (≈ 23 s) y después es negativa, porque la gravedad y la resistencia del aire
  frenan al cohete.
- A los 60 s la aceleración es negativa (≈ −12.6 m/s²) y la velocidad es cero:
  el cohete está frenándose al llegar al apogeo.
============================================================
"""
mostrar(5, ph.acelerometro_virtual)


"""
============================================================
APARTADO 6: ALTITUD DEL APOGEO
Resultado: h(60 s) = 17 349.44 m
------------------------------------------------------------
- La altitud es el área bajo la curva v(t). Como la velocidad es positiva durante
  todo el vuelo, el cohete solo sube.
- A los 60 s la velocidad vale cero: ese instante es el apogeo (punto más alto).
- Velocidad media = 17 349 / 60 ≈ 289 m/s, muy cercana a 300 m/s. Esto justifica la
  hipótesis h ≈ 300·t del apartado 3 (solo un 3.7 % de diferencia con los 18 km).
- 17.3 km está por encima de la tropopausa (11 km), en la estratosfera: es una
  altitud típica de un cohete sonda pequeño.
============================================================
"""
mostrar(6, ph.altitud_apogeo)


"""
============================================================
APARTADO 7: PRESIÓN DINÁMICA MÁXIMA (MAX-Q)
Resultado: Max-Q = 76.16 kPa en t = 17.04 s (h = 4.56 km)
------------------------------------------------------------
- La presión dinámica q = ½·ρ·v² es la carga del aire sobre la estructura.
  Con ρ ≈ 0.78 kg/m³ y v ≈ 443 m/s: ½·0.78·443² ≈ 76 kPa, lo mismo que se obtiene.
- Al principio q crece porque el cohete acelera, pero al subir el aire es cada vez
  menos denso. Por eso el Max-Q llega ANTES que la velocidad máxima (17 s < 23 s):
  después, aunque v siga siendo alta, ρ ha caído demasiado.
- Ocurre a 4.6 km, en la troposfera, donde el aire todavía es denso.
- 76 kPa ≈ 0.75 atm: decenas de kPa, el orden de magnitud de los lanzamientos reales.
  Es el momento de máxima carga aerodinámica del vuelo.
- Con el modelo lineal h = 300·t sale 72.4 kPa, solo un 5 % menos: la hipótesis es
  una buena aproximación.
============================================================
"""
mostrar(7, ph.presion_dinamica_max_q)


"""
============================================================
APARTADO 8: CALENTAMIENTO AERODINÁMICO DE LA PUNTA
Resultado: T punta máx = 83.4 °C a los 20.32 s, con el aire a −24.6 °C
------------------------------------------------------------
- En la punta el aire choca y se frena hasta velocidad cero: su energía cinética se
  convierte en calor (T0 = T + v²/2cp, con cp = 1004.5 J/(kg·K)).
- Por eso la punta siempre está igual o más caliente que el aire, y el calentamiento
  solo depende de la velocidad: v²/2cp = 108 °C, justo la diferencia 83.4 − (−24.6).
- Con el cohete parado (despegue y apogeo) no hay calentamiento: T0 = T.
- El máximo (20.3 s) está cerca de la velocidad máxima (23 s); llega algo antes
  porque arriba el aire exterior es cada vez más frío.
- 83 °C es una temperatura que soporta sin problema una punta de aluminio, así que a
  Mach 1.5 no hace falta escudo térmico.
============================================================
"""
mostrar(8, ph.temperatura_estancamiento_punta)

print()
print("=" * 70)
print("  Todos los resultados son coherentes con la física del vuelo.")
print("=" * 70)
