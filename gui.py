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


def _regimen(M):
    """Régimen de vuelo según el número de Mach."""
    if M < 0.8:
        return "subsónico"
    if M <= 1.2:
        return "transónico"
    return "supersónico"


def _texto_cursor(numero, t, y, x_curva, y_curva, curvas, h_acumulada=None):
    """Texto del cartel del cursor según el apartado.
    h_acumulada: altitud acumulada del apartado 6 calculada offline (precalculo.py)."""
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
        if h_acumulada is not None:                        # precalculada: solo se interpola
            h = float(np.interp(t, x_curva, h_acumulada))
        else:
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


def _dibujar_cursor(ax, numero, curvas, t_cursor, h_acumulada=None):
    """Cursor que recorre la curva: punto, línea vertical y cartel con los valores en ese instante.
    En el apartado 6 sombrea además el área bajo v(t) hasta el cursor (= altitud recorrida).
    Devuelve la lista de elementos dibujados, para poder borrarlos al mover el slider."""
    elementos = []
    x = np.asarray(curvas[0][0], float)                   # se recorre la primera curva
    y = np.asarray(curvas[0][1], float)
    y_cursor = float(np.interp(t_cursor, x, y))

    if numero == 6:                                       # Área bajo v(t) hasta t = altitud
        tramo = x <= t_cursor
        x_area = np.append(x[tramo], t_cursor)
        y_area = np.append(y[tramo], y_cursor)
        elementos.append(ax.fill_between(x_area, y_area, color=ARENA, alpha=0.28, zorder=2,
                                         label="Área = altitud recorrida", animated=True))

    elementos.append(ax.axvline(t_cursor, color=ARENA, linestyle="-", lw=0.8, alpha=0.35, zorder=2,
                                animated=True))
    elementos += ax.plot(t_cursor, y_cursor, "o", markersize=9, markerfacecolor=BG_FIGURA,
                         markeredgecolor=ARENA, markeredgewidth=2, zorder=6, animated=True)

    lado_izq = t_cursor > x.min() + 0.7 * (x.max() - x.min())   # al final, cartel a la izquierda
    abajo = (y_cursor - y.min()) < 0.4 * (y.max() - y.min())      # punto bajo: cartel por encima
    elementos.append(ax.annotate(_texto_cursor(numero, t_cursor, y_cursor, x, y, curvas, h_acumulada),
                xy=(t_cursor, y_cursor), xytext=(-14 if lado_izq else 14, 12 if abajo else -10),
                textcoords="offset points", ha="right" if lado_izq else "left",
                va="bottom" if abajo else "top",
                family="monospace", fontsize=8.5, color=TEXTO_PRI, zorder=7, multialignment="left",
                animated=True,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=BG_FIGURA, edgecolor=ARENA, alpha=0.9)))
    return elementos


def _dibujar_mach(ax, datos, mach):
    """Apartado 4: línea horizontal del Mach del slider y bola en el cruce t_c.
    t_c es el que calculó my_newton en physics.py (tabla precalculada); no se recalcula aquí.
    Devuelve los elementos dibujados para poder moverlos sin redibujar la gráfica entera."""
    elementos = [ax.axhline(mach, color=TERRACOTA, linestyle="--", lw=1.5, zorder=2,
                            label="Mach crítico", animated=True)]
    puntos = [c for c in datos.get("curvas", []) if len(np.atleast_1d(c[0])) == 1]
    if puntos:                                            # el cohete alcanza ese Mach
        t_c = float(np.atleast_1d(puntos[0][0])[0])
        elementos.append(ax.axvline(t_c, color=SALVIA, linestyle=":", lw=1.2, alpha=0.8, zorder=2,
                                    animated=True))
        elementos += ax.plot(t_c, mach, "o", color=SALVIA, markersize=10, markeredgecolor=TEXTO_PRI,
                             markeredgewidth=1.2, zorder=5, label="t_c (Newton)", animated=True)
    return elementos


def _resumen(datos, numero):
    """Texto de la caja de telemetría."""
    return (f"APARTADO {numero}\n"
            f"──────────────────\n"
            f"{datos['texto']}")


def _dibujar_info(ax_info, datos, numero):
    """Caja de telemetría con el resultado numérico del apartado."""
    ax_info.clear()
    ax_info.axis("off")
    ax_info.text(0.0, 1.0, _resumen(datos, numero), transform=ax_info.transAxes, va="top",
                 family="monospace", fontsize=8.5, color=TEXTO_PRI, linespacing=1.6,
                 bbox=dict(boxstyle="round,pad=0.7", facecolor=BG_PANEL, edgecolor=BORDE))


def _leyenda(ax):
    ax.legend(loc="best", facecolor=BG_FIGURA, edgecolor=BORDE, framealpha=0.9, fontsize=9)


def dibujar(ax, ax_info, datos, numero, mach_slider=None, t_cursor=None):
    """Dibuja en el eje principal el apartado y su resultado numérico en la caja de telemetría.
      - mach_slider: valor del Slider de Mach crítico (apartado 4) -> bola en el cruce t_c
      - t_cursor:    valor del Slider de tiempo (apartados 3, 4, 6, 7 y 8) -> cursor que recorre la curva
    Devuelve las curvas dibujadas y los elementos que se mueven con los sliders."""
    ax.clear()
    curvas = list(datos.get("curvas", []))
    if mach_slider is not None:                           # Apartado 4: solo M(t); línea y bola aparte
        curvas = curvas[:1]
    moviles = {"curvas": curvas, "cursor": [], "mach": []}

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

    # --- Apartado 4: línea del Mach del slider y bola en t_c ---
    if mach_slider is not None and curvas:
        moviles["mach"] = _dibujar_mach(ax, datos, mach_slider)
        ax.set_ylim(0, 2.6)                               # eje fijo: cabe cualquier Mach del slider

    # --- Apartados 3, 4, 6 y 8: cursor de tiempo que recorre la curva ---
    if t_cursor is not None and curvas:
        moviles["cursor"] = _dibujar_cursor(ax, numero, curvas, t_cursor, datos.get("h_acumulada"))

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
        _leyenda(ax)

    # --- Caja de telemetría (resultado numérico) ---
    _dibujar_info(ax_info, datos, numero)
    return moviles


# ==========================================
# VENTANA PRINCIPAL
# ==========================================
def lanzar_dashboard(resultados, tabla_mach):
    """
    Crea la ventana única del dashboard.

    Parámetros:
        resultados: {1: datos_ap1, ..., 8: datos_ap8}, calculados OFFLINE en precalculo.py
        tabla_mach: {mach: datos_ap4}, el apartado 4 ya resuelto para cada valor del Slider
                    (0.80, 0.81, ..., 2.50). Al mover el Slider solo se consulta: no se calcula nada.

    Para que los sliders no se "laggeen" se usa BLITTING:
        1. Se guarda una "foto" de la ventana sin los elementos que se mueven.
        2. Al mover un slider se pega la foto y solo se pintan encima el cursor / la bola.
        Así no se repinta la ventana entera (gráfica, ejes, botones, textos...) en cada movimiento.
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

    # Los sliders no repintan la ventana entera; de eso se encarga refrescar()
    slider.drawon = False
    slider_t.drawon = False
    ax_slider.set_animated(True)      # los sliders tampoco van en la foto del fondo
    ax_tiempo.set_animated(True)

    estado = {"apartado": numeros[0],
              "cursor": [],        # elementos del cursor de tiempo (se mueven)
              "mach": [],          # línea y bola del apartado 4 (se mueven)
              "info": None,        # texto de resultados del apartado 4 (cambia con el Mach)
              "curvas": [],        # curvas dibujadas del apartado actual
              "foto": None}        # foto del fondo para el blitting

    # ---------- BLITTING: foto del fondo + pintar solo lo que se mueve ----------
    def pintar_lo_que_se_mueve():
        for ax_w in (ax_slider, ax_tiempo):
            if ax_w.get_visible():
                fig.draw_artist(ax_w)                        # el slider en su posición actual
        for elemento in estado["cursor"] + estado["mach"] + ([estado["info"]] if estado["info"] else []):
            fig.draw_artist(elemento)

    def guardar_foto(evento):
        """Cada vez que se dibuja la ventana entera, se guarda una foto del fondo."""
        estado["foto"] = fig.canvas.copy_from_bbox(fig.bbox)
        pintar_lo_que_se_mueve()

    def refrescar():
        """Pega la foto del fondo y pinta encima solo los sliders y lo que se mueve."""
        if estado["foto"] is None:                           # aún no hay foto: dibujo normal
            fig.canvas.draw_idle()
            return
        fig.canvas.restore_region(estado["foto"])
        pintar_lo_que_se_mueve()
        fig.canvas.blit(fig.bbox)

    fig.canvas.mpl_connect("draw_event", guardar_foto)

    def borrar(elementos):
        for elemento in elementos:
            elemento.remove()

    # ---------- Cambiar de apartado: aquí sí se dibuja todo ----------
    def mostrar(numero):
        """Dibuja el apartado completo y muestra/oculta los controles."""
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

        moviles = dibujar(ax_principal, ax_info, resultados[numero], numero,
                          mach_slider=round(slider.val, 2) if es_ap4 else None,
                          t_cursor=slider_t.val if con_cursor else None)
        estado["curvas"], estado["cursor"], estado["mach"] = moviles["curvas"], moviles["cursor"], moviles["mach"]
        estado["info"] = None
        if es_ap4:                                           # el texto de resultados cambia con el Mach
            estado["info"] = ax_info.texts[0]
            estado["info"].set_animated(True)
        fig.canvas.draw_idle()                               # dibujo completo (y nueva foto del fondo)

    def al_elegir_apartado(etiqueta):
        mostrar(numeros[nombres.index(etiqueta)])           # "4. Régimen..." -> 4

    # ---------- Sliders: solo se consulta y se mueve lo necesario ----------
    def al_mover_slider(valor):
        """Mach crítico: se toma el resultado YA calculado y se mueven la línea y la bola."""
        mach = round(valor, 2)
        resultados[4] = tabla_mach[mach]                     # consulta, no cálculo
        if estado["apartado"] == 4:
            borrar(estado["mach"])
            estado["mach"] = _dibujar_mach(ax_principal, resultados[4], mach)
            estado["info"].set_text(_resumen(resultados[4], 4))
        refrescar()

    def al_mover_tiempo(valor):
        """Tiempo: se borra el cursor y se dibuja en el nuevo instante."""
        numero = estado["apartado"]
        if numero in APARTADOS_CURSOR and estado["curvas"]:
            borrar(estado["cursor"])
            estado["cursor"] = _dibujar_cursor(ax_principal, numero, estado["curvas"], valor,
                                               resultados[numero].get("h_acumulada"))
        refrescar()

    def al_pulsar_boton(evento):
        slider.set_val(MACH_DEFECTO)                         # vuelve a Mach 1.2

    def al_pulsar_max_q(evento):
        """Lleva el cursor de tiempo al instante de Max-Q del apartado 7."""
        slider_t.set_val(float(resultados[7]["t_max_q"]))

    radio.on_clicked(al_elegir_apartado)
    slider.on_changed(al_mover_slider)
    slider_t.on_changed(al_mover_tiempo)
    boton.on_clicked(al_pulsar_boton)
    boton_q.on_clicked(al_pulsar_max_q)

    fig.widgets = (radio, slider, boton, slider_t, boton_q)                     # Guardamos los widgets para que no se borren
    mostrar(numeros[0])                                      # Vista inicial: apartado 1
    plt.show()
