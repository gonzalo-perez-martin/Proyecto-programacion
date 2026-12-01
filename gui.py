"""
gui.py
Interfaz gráfica del dashboard AeroPy-I (tema "Control de Misión").

Requisitos de la guía:
  - UNA sola ventana interactiva con matplotlib.widgets
  - Panel izquierdo con RadioButtons para elegir el apartado
  - Un Slider que controla un parámetro físico (Mach crítico del apartado 4, entre 0.8 y 2.5)
    (+ un Slider de tiempo extra que recorre la curva en los apartados 3, 4, 6, 7 y 8,
       y un botón "Ir a Max-Q" en el apartado 7)
  - El resultado numérico de cada apartado se muestra sobre la figura (ax.text) y se actualiza

Cada apartado de physics.py devuelve un diccionario con lo necesario para dibujarlo:
    {
        "titulo":  str,
        "xlabel":  str,
        "ylabel":  str,
        "curvas":  [ (x, y, estilo, etiqueta), ... ],   # estilo: "-", "o", "--", "ro", "k--", etc.
        "barras":  (etiquetas, valores)  o  None,        # opcional, p. ej. apartado 1
        "texto":   str,                                  # resultado numérico a mostrar
        "escala":  "loglog"                              # opcional: ejes logarítmicos (apartado 8)
    }
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.widgets import RadioButtons, Slider, Button

# ==========================================
# PALETA DE COLORES (Tema Control de Misión, tonos apagados)
# ==========================================
BG_FIGURA = "#0f172a"   # Azul pizarra muy oscuro (fondo ventana)
BG_PANEL  = "#1e293b"   # Gris pizarra (fondo gráficas y cajas)
BORDE     = "#334155"   # Bordes suaves y rejilla
TEXTO_PRI = "#e2e8f0"   # Blanco hueso (títulos y texto principal)
TEXTO_SEC = "#94a3b8"   # Gris claro (etiquetas secundarias)

ACERO     = "#7aa2c7"   # Azul acero (curva principal)
ARENA     = "#d6a76c"   # Arena (puntos experimentales / secundario)
SALVIA    = "#86b7a0"   # Verde salvia (referencias)
TERRACOTA = "#c97b6b"   # Terracota (alertas / límites)
LAVANDA   = "#a3a0cf"   # Lavanda
ROSA      = "#c98c9a"   # Rosa viejo
ARENA_OSC = "#a8773f"   # Arena oscuro (barra central del apartado 1)

CICLO = [ACERO, ARENA, SALVIA, LAVANDA, ROSA, TERRACOTA]
CICLO_BARRAS = [ACERO, ARENA_OSC, SALVIA, LAVANDA, ROSA, TERRACOTA]

# Colores "puros" de Matplotlib ("r", "k", "b"...) -> equivalentes apagados
EQUIVALENTES = {"#ff0000": TERRACOTA, "#000000": TEXTO_PRI, "#0000ff": ACERO,
                "#008000": SALVIA, "#ffff00": ARENA, "#ff00ff": ROSA}

plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": BG_FIGURA,
    "axes.facecolor":   BG_PANEL,
    "axes.edgecolor":   BORDE,
    "axes.labelcolor":  TEXTO_PRI,
    "axes.prop_cycle":  plt.cycler(color=CICLO),
    "text.color":       TEXTO_PRI,
    "xtick.color":      TEXTO_SEC,
    "ytick.color":      TEXTO_SEC,
    "grid.color":       BORDE,
    "font.sans-serif":  "DejaVu Sans",
    "lines.linewidth":  2.0,
})

MACH_DEFECTO = 1.2

# Posiciones de la gráfica principal: [izquierda, abajo, ancho, alto]
POS_GRAFICA_NORMAL = [0.255, 0.07, 0.725, 0.83]   # Sin slider: ocupa casi toda la altura
POS_GRAFICA_AP4    = [0.255, 0.22, 0.725, 0.68]   # Con dos sliders (Mach + tiempo)
POS_GRAFICA_CURSOR = [0.255, 0.16, 0.725, 0.74]   # Con un slider (solo tiempo)

APARTADOS_CURSOR = (3, 4, 6, 7, 8)   # Apartados con slider de tiempo para recorrer la curva
PENDIENTE_H = 300.0               # Hipótesis del enunciado (apartado 3): h(t) = 300·t [m]


# ==========================================
# ELEMENTOS VISUALES
# ==========================================
def dibujar_logo_vectorial(ax):
    """Dibuja un emblema minimalista de AeroPy-I sin depender de archivos externos."""
    ax.set_facecolor(BG_FIGURA)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    t = np.linspace(0.3, 2.9, 50)                                   # Arco de trayectoria
    ax.plot(t, 1.0 + 2.0 * np.sin((t - 0.3) * np.pi / 2.6), color=ACERO, lw=2)
    ax.plot(1.6, 3.0, "o", color=ARENA, markersize=5)               # Apogeo

    ax.text(3.4, 2.2, "AEROPY-I", fontsize=13, fontweight="bold", color=TEXTO_PRI)
    ax.text(3.4, 1.1, "FLIGHT TELEMETRY", fontsize=7, color=ACERO, family="monospace")


def _apagar_color(linea):
    """Sustituye los colores puros de Matplotlib ("r", "k"...) por su equivalente de la paleta."""
    for get, sets in ((linea.get_color, (linea.set_color,)),
                      (linea.get_markerfacecolor, (linea.set_markerfacecolor, linea.set_markeredgecolor))):
        nuevo = EQUIVALENTES.get(mcolors.to_hex(get()))
        if nuevo:
            for s in sets:
                s(nuevo)


def _cruce_ascendente(t, M, mach_obj):
    """Primer instante (rama de subida) en que la curva M(t) alcanza mach_obj, interpolando
    linealmente entre las dos muestras que lo rodean. Devuelve None si no se alcanza."""
    t, M = np.asarray(t, float), np.asarray(M, float)
    i_max = int(np.argmax(M))
    if M[i_max] < mach_obj:
        return None
    t_sub, M_sub = t[:i_max + 1], M[:i_max + 1]          # rama ascendente (M creciente)
    return float(np.interp(mach_obj, M_sub, t_sub))


def _regimen(M):
    """Régimen de vuelo según el número de Mach."""
    if M < 0.8:
        return "subsónico"
    if M <= 1.2:
        return "transónico"
    return "supersónico"


def _texto_cursor(numero, t, y, x_curva, y_curva, curvas):
    """Texto del cartel del cursor según el apartado."""
    if numero == 3:                                       # Temperatura ambiente T(t)
        h = PENDIENTE_H * t
        if h <= 11000:
            capa = "troposfera"
        elif h <= 14000:
            capa = "estratosfera (isoterma)"
        else:
            capa = "fuera de tabla (isoterma)"
        return (f"t = {t:5.1f} s\nh = {h:7.0f} m\n"
                f"T = {y:6.2f} K ({y - 273.15:+.1f} °C)\n{capa}")
    if numero == 4:                                       # Número de Mach M(t)
        return f"t = {t:5.1f} s\nM = {y:5.3f}\n{_regimen(y)}"
    if numero == 6:                                       # Velocidad v(t) y altitud acumulada
        h = _integral_hasta(x_curva, y_curva, t)
        return f"t = {t:5.1f} s\nv = {y:6.1f} m/s\nh = {h:8.1f} m"
    if numero == 7:                                       # Presión dinámica q(t)
        texto = f"t = {t:5.1f} s\nq = {y:6.2f} kPa\n{100 * y / np.max(y_curva):5.1f} % de Max-Q"
        if len(curvas) > 1 and len(np.atleast_1d(curvas[1][0])) > 1:
            q_lin = float(np.interp(t, np.asarray(curvas[1][0], float), np.asarray(curvas[1][1], float)))
            texto += f"\nLineal = {q_lin:6.2f} kPa"
        return texto
    if numero == 8 and len(curvas) > 1:                   # Temperatura de la punta y del aire
        T_aire = float(np.interp(t, np.asarray(curvas[1][0], float), np.asarray(curvas[1][1], float)))
        return (f"t = {t:5.1f} s\nPunta = {y:6.1f} °C\nAire  = {T_aire:6.1f} °C\n"
                f"ΔT    = {y - T_aire:6.1f} °C")
    return f"x = {t:.2f}\ny = {y:.3f}"


def _integral_hasta(x, y, x_fin):
    """Integral de y(x) desde el inicio hasta x_fin por la regla del trapecio
    (acumulada en los nodos e interpolada linealmente en x_fin)."""
    acumulada = np.concatenate(([0.0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))))
    return float(np.interp(x_fin, x, acumulada))


def _dibujar_cursor(ax, numero, curvas, t_cursor):
    """Cursor que recorre la curva: punto, línea vertical y cartel con los valores en ese instante.
    En el apartado 6 sombrea además el área bajo v(t) hasta el cursor (= altitud recorrida)."""
    x = np.asarray(curvas[0][0], float)                   # se recorre la primera curva
    y = np.asarray(curvas[0][1], float)
    y_cursor = float(np.interp(t_cursor, x, y))

    if numero == 6:                                       # Área bajo v(t) hasta t = altitud
        tramo = x <= t_cursor
        x_area = np.append(x[tramo], t_cursor)
        y_area = np.append(y[tramo], y_cursor)
        ax.fill_between(x_area, y_area, color=ARENA, alpha=0.28, zorder=2,
                        label="Área = altitud recorrida")

    ax.axvline(t_cursor, color=ARENA, linestyle="-", lw=0.8, alpha=0.35, zorder=2)
    ax.plot(t_cursor, y_cursor, "o", markersize=9, markerfacecolor=BG_FIGURA,
            markeredgecolor=ARENA, markeredgewidth=2, zorder=6)

    lado_izq = t_cursor > x.min() + 0.7 * (x.max() - x.min())   # al final, cartel a la izquierda
    abajo = (y_cursor - y.min()) < 0.4 * (y.max() - y.min())      # punto bajo: cartel por encima
    ax.annotate(_texto_cursor(numero, t_cursor, y_cursor, x, y, curvas),
                xy=(t_cursor, y_cursor), xytext=(-14 if lado_izq else 14, 12 if abajo else -10),
                textcoords="offset points", ha="right" if lado_izq else "left",
                va="bottom" if abajo else "top",
                family="monospace", fontsize=8.5, color=TEXTO_PRI, zorder=7, multialignment="left",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_FIGURA, edgecolor=ARENA, alpha=0.9))


def dibujar(ax, ax_info, datos, numero, mach_slider=None, t_cursor=None):
    """Dibuja en el eje principal el apartado y su resultado numérico en la caja de telemetría.
      - mach_slider: valor del Slider de Mach crítico (apartado 4) -> bola en el cruce t_c
      - t_cursor:    valor del Slider de tiempo (apartados 3, 4, 6, 7 y 8) -> cursor que recorre la curva"""
    ax.clear()
    curvas = list(datos.get("curvas", []))
    if mach_slider is not None:                           # Apartado 4: la bola la pone la GUI
        curvas = [c for c in curvas if len(np.atleast_1d(c[0])) > 1]

    # --- Gráfico de barras (p. ej. apartado 1), con el valor encima de cada barra ---
    if datos.get("barras") is not None:
        etiquetas, valores = datos["barras"]
        barras = ax.bar(etiquetas, valores, color=CICLO_BARRAS[:len(valores)], width=0.5,
                        edgecolor=BG_FIGURA, linewidth=1.2, zorder=3, alpha=0.9)
        ax.bar_label(barras, fmt="%.1f", padding=4, color=TEXTO_PRI, fontsize=10)
        ax.margins(y=0.15)

    # --- Curvas / puntos (la primera línea continua lleva un sombreado suave debajo) ---
    sombreado = False
    for x, y, estilo, etiqueta in curvas:
        for linea in ax.plot(x, y, estilo, label=etiqueta, zorder=3):
            _apagar_color(linea)
            y_arr = np.asarray(y, float)
            cerca_de_cero = np.min(y_arr) <= 0.15 * np.max(np.abs(y_arr))   # sombrear solo si la curva parte de ~0
            if (not sombreado and numero not in (6, 8) and datos.get("escala") != "loglog"
                    and linea.get_linestyle() == "-"
                    and len(np.atleast_1d(x)) > 2 and cerca_de_cero):
                ax.fill_between(x, y, color=linea.get_color(), alpha=0.08, zorder=2)
                sombreado = True

    # --- Apartado 4: bola en el cruce M(t) = Mach del slider, que se mueve con él ---
    if mach_slider is not None and curvas:
        t_M, M_t = curvas[0][0], curvas[0][1]              # la primera curva es M(t)
        t_c = _cruce_ascendente(t_M, M_t, mach_slider)
        if t_c is not None:
            ax.axvline(t_c, color=SALVIA, linestyle=":", lw=1.2, alpha=0.8, zorder=2)
            ax.plot(t_c, mach_slider, "o", color=SALVIA, markersize=10, markeredgecolor=TEXTO_PRI,
                    markeredgewidth=1.2, zorder=5, label=f"t_c = {t_c:.2f} s")

    # --- Apartados 3, 4, 6 y 8: cursor de tiempo que recorre la curva ---
    if t_cursor is not None and curvas:
        _dibujar_cursor(ax, numero, curvas, t_cursor)

    # --- Escala logarítmica en ambos ejes (p. ej. apartado 8: estudio de convergencia) ---
    if datos.get("escala") == "loglog":
        ax.set_xscale("log")
        ax.set_yscale("log")

    # --- Títulos, ejes y rejilla ---
    ax.set_title(datos["titulo"], fontsize=13, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(datos["xlabel"])
    ax.set_ylabel(datos["ylabel"], labelpad=8)
    ax.grid(True, linestyle="--", alpha=0.45, zorder=0)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    if curvas:
        ax.legend(loc="best", facecolor=BG_FIGURA, edgecolor=BORDE, framealpha=0.9, fontsize=9)

    # --- Caja de telemetría (resultado numérico) ---
    ax_info.clear()
    ax_info.axis("off")
    resumen = (f"APARTADO {numero}\n"
               f"──────────────────\n"
               f"{datos['texto']}")
    ax_info.text(0.0, 1.0, resumen, transform=ax_info.transAxes, va="top",
                 family="monospace", fontsize=8.5, color=TEXTO_PRI, linespacing=1.6,
                 bbox=dict(boxstyle="round,pad=0.7", facecolor=BG_PANEL, edgecolor=BORDE))


# ==========================================
# VENTANA PRINCIPAL
# ==========================================
def lanzar_dashboard(resultados, recalcular_apartado4):
    """
    Crea la ventana única del dashboard.

    Parámetros:
        resultados: diccionario {1: datos_ap1, ..., N: datos_apN} devuelto por physics.py
        recalcular_apartado4: función que recibe el Mach crítico y devuelve los datos del apartado 4
                              (se llama cada vez que se mueve el Slider)
    """
    fig = plt.figure(figsize=(14, 8))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("AeroPy-I | Dashboard de telemetría")

    # --- Distribución de zonas: columna izquierda estrecha, gráfica grande ---
    ax_logo      = fig.add_axes([0.015, 0.88, 0.16, 0.09])
    ax_radio     = fig.add_axes([0.015, 0.48, 0.16, 0.37], facecolor=BG_PANEL)
    ax_info      = fig.add_axes([0.020, 0.07, 0.15, 0.36])
    ax_principal = fig.add_axes(POS_GRAFICA_NORMAL)
    ax_slider    = fig.add_axes([0.30, 0.105, 0.50, 0.03])   # Slider de Mach crítico
    ax_tiempo    = fig.add_axes([0.30, 0.050, 0.50, 0.03])   # Slider de tiempo (cursor)
    ax_boton     = fig.add_axes([0.86, 0.095, 0.12, 0.05])   # Botón volver a Mach 1.2
    ax_boton_q   = fig.add_axes([0.86, 0.040, 0.12, 0.05])   # Botón ir a Max-Q (apartado 7)

    dibujar_logo_vectorial(ax_logo)

    # --- Panel RadioButtons: un botón por apartado (nombre tomado de su título) ---
    numeros = sorted(resultados)
    nombres = []
    for k in numeros:
        nombre = resultados[k]["titulo"].split(":")[-1].strip()
        nombres.append(f"{k}. {nombre if len(nombre) <= 22 else nombre[:21] + '…'}")

    ax_radio.set_title("APARTADO", fontsize=9, fontweight="bold", color=TEXTO_SEC, loc="left", pad=6)
    for lado in ax_radio.spines.values():
        lado.set_color(BORDE)
    n = len(nombres)
    try:                                                     # Matplotlib >= 3.7: círculos más visibles
        radio = RadioButtons(ax_radio, nombres, activecolor=ACERO,
                             radio_props={"s": [70] * n, "edgecolor": [TEXTO_SEC] * n})
    except TypeError:                                        # Versiones antiguas
        radio = RadioButtons(ax_radio, nombres, activecolor=ACERO)
    for label in radio.labels:
        label.set_color(TEXTO_PRI)
        label.set_fontsize(9)

    # --- Slider (solo visible en el apartado 4) ---
    slider = Slider(ax_slider, "Mach crítico ", 0.8, 2.5, valinit=MACH_DEFECTO,
                    valstep=0.01, valfmt="%.2f", color=ACERO, track_color=BG_PANEL,
                    initcolor=ARENA, handle_style={"facecolor": ACERO, "edgecolor": TEXTO_PRI, "size": 12})
    slider.label.set_color(TEXTO_PRI)
    slider.valtext.set_color(ACERO)
    slider.valtext.set_family("monospace")

    # --- Slider de tiempo: recorre la curva (visible en los apartados 3, 4, 6, 7 y 8) ---
    tiempos = [np.asarray(resultados[k]["curvas"][0][0], float)
               for k in APARTADOS_CURSOR if k in resultados and resultados[k].get("curvas")]
    t_curva = np.concatenate(tiempos)
    slider_t = Slider(ax_tiempo, "Tiempo [s] ", float(t_curva.min()), float(t_curva.max()),
                      valinit=float(t_curva.min()), valfmt="%.1f s", color=ARENA,
                      track_color=BG_PANEL, initcolor="none",
                      handle_style={"facecolor": ARENA, "edgecolor": TEXTO_PRI, "size": 12})
    slider_t.label.set_color(TEXTO_PRI)
    slider_t.valtext.set_color(ARENA)
    slider_t.valtext.set_family("monospace")

    # --- Botón para volver a Mach 1.2 (solo visible en el apartado 4) ---
    boton = Button(ax_boton, f"↺  Mach {MACH_DEFECTO}", color=BG_PANEL, hovercolor=BORDE)
    boton.label.set_color(TEXTO_PRI)
    boton.label.set_fontsize(9)
    for lado in ax_boton.spines.values():
        lado.set_color(BORDE)

    # --- Botón para saltar al instante de Max-Q (solo visible en el apartado 7) ---
    boton_q = Button(ax_boton_q, "★  Ir a Max-Q", color=BG_PANEL, hovercolor=BORDE)
    boton_q.label.set_color(TEXTO_PRI)
    boton_q.label.set_fontsize(9)
    for lado in ax_boton_q.spines.values():
        lado.set_color(BORDE)

    estado = {"apartado": numeros[0]}

    def mostrar(numero):
        """Dibuja el apartado y muestra/oculta los controles del apartado 4."""
        estado["apartado"] = numero
        es_ap4 = (numero == 4)
        con_cursor = numero in APARTADOS_CURSOR
        es_ap7 = (numero == 7)
        for ax_w, widget, visible in ((ax_slider, slider, es_ap4), (ax_boton, boton, es_ap4),
                                      (ax_tiempo, slider_t, con_cursor), (ax_boton_q, boton_q, es_ap7)):
            ax_w.set_visible(visible)
            widget.set_active(visible)
        if es_ap4:
            ax_principal.set_position(POS_GRAFICA_AP4)
        elif con_cursor:
            ax_principal.set_position(POS_GRAFICA_CURSOR)
        else:
            ax_principal.set_position(POS_GRAFICA_NORMAL)
        dibujar(ax_principal, ax_info, resultados[numero], numero,
                mach_slider=round(slider.val, 2) if es_ap4 else None,
                t_cursor=slider_t.val if con_cursor else None)
        fig.canvas.draw_idle()

    def al_elegir_apartado(etiqueta):
        mostrar(numeros[nombres.index(etiqueta)])           # "4. Régimen..." -> 4

    def al_mover_slider(valor):
        resultados[4] = recalcular_apartado4(round(valor, 2))  # Recalcula t_c con el nuevo Mach
        if estado["apartado"] == 4:
            mostrar(4)

    def al_mover_tiempo(valor):
        if estado["apartado"] in APARTADOS_CURSOR:           # Solo redibuja: no hay que recalcular
            mostrar(estado["apartado"])

    def al_pulsar_boton(evento):
        slider.set_val(MACH_DEFECTO)                         # Vuelve a 1.2 (y recalcula)

    def al_pulsar_max_q(evento):
        """Lleva el cursor de tiempo al instante de Max-Q del apartado 7."""
        datos = resultados[7]
        if "t_max_q" in datos:                               # instante calculado en physics.py
            t_q = float(datos["t_max_q"])
        else:                                                # si no, el máximo de la curva q(t)
            x, y = (np.asarray(c, float) for c in datos["curvas"][0][:2])
            t_q = float(x[np.argmax(y)])
        slider_t.set_val(t_q)

    radio.on_clicked(al_elegir_apartado)
    slider.on_changed(al_mover_slider)
    slider_t.on_changed(al_mover_tiempo)
    boton.on_clicked(al_pulsar_boton)
    boton_q.on_clicked(al_pulsar_max_q)

    fig.widgets = (radio, slider, boton, slider_t, boton_q)                     # Guardamos los widgets para que no se borren
    mostrar(numeros[0])                                      # Vista inicial: apartado 1
    plt.show()
