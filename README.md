# Grupo 3. Telemetría y Dinámica de Vuelo del Cohete Sonda AeroPy-I

## Integrantes del grupo:

- Nicolás Rosillo Carbajal
- Matías Rojas Leaños
- Matías Rodríguez Ramírez
- Iván Roldán Beltrán
- Gonzalo Pérez Martín

## Cómo ejecutarlo

```
pip install -r requirements.txt
python main.py
```

- `python verify_math.py`: validación matemática de los métodos propios (`my_`) frente a soluciones exactas.
- `python verify_physics.py`: resultados de cada apartado y su justificación física.

## Estructura del proyecto

| Archivo | Contenido |
|---|---|
| `mathematics.py` | Métodos numéricos: implementaciones propias (`my_`) y de NumPy/SciPy |
| `physics.py` | Datos del cohete y los 8 apartados (balance de masas, calibración, temperatura, régimen transónico, acelerómetro, apogeo, Max-Q y temperatura de estancamiento) |
| `offline.py` | Cálculo offline de todos los resultados (se guardan en `resultados.pkl`) |
| `gui.py` | Dashboard interactivo con matplotlib |
| `main.py` | Punto de entrada: carga los resultados y abre el dashboard |
| `verify_math.py` / `verify_physics.py` | Validación matemática y física |
