# Aprendizaje por refuerzo profundo para carteras híbridas de acciones y criptoactivos

Código del Trabajo Final de Máster *Diseño y simulación de un agente de inversión inteligente
para la gestión dinámica de carteras híbridas (acciones y criptoactivos) mediante Deep
Reinforcement Learning* (Máster Universitario en Ciencia de Datos, Universitat Oberta de
Catalunya, 2026).

El proyecto entrena agentes PPO y SAC para gestionar a diario una cartera solo larga formada por
cuatro fondos cotizados de renta variable (SPY, QQQ, IWM y EFA), tres criptoactivos (BTC, ETH y
SOL) y efectivo, con costes de transacción y deslizamiento. La pregunta principal es si las
probabilidades de los mercados de predicción de Polymarket, sobre las decisiones de tipos de la
Reserva Federal y sobre los precios de los criptoactivos, mejoran a un agente que solo observa
precios e indicadores técnicos.

## Resultados principales

- En el periodo de test de 2025 y 2026, las señales de Polymarket no mejoraron a los agentes: su
  efecto fue pequeño y de signo negativo.
- PPO fue más estable que SAC entre semillas y entre ventanas.
- Una recompensa que penaliza las caídas consiguió la menor caída máxima de todas las
  estrategias, con una rentabilidad casi nula. Ningún agente superó a la cartera de mínima
  varianza.
- En el mercado bajista de 2022, los agentes perdieron menos que las referencias porque podían
  refugiarse en el efectivo.

Los resultados completos, los contrastes estadísticos y su discusión están en la memoria del TFM.

## Método en breve

- **Entorno:** un entorno de Gymnasium con decisiones diarias a las 20:00 UTC, un coste del 0,15%
  sobre el valor negociado (0,10% de comisión y 0,05% de deslizamiento) y ajuste parcial: cada
  día la cartera recorre el 10% de la distancia hasta los pesos objetivo del agente.
- **Recompensas:** ratio de Sharpe diferencial (`dsr`), desviación a la baja diferencial (`ddr`)
  y rentabilidad logarítmica con penalización de las caídas (`logdd`).
- **Validación:** *walk-forward* con ventana expansiva, tramos de test trimestrales y cinco días
  hábiles de separación entre entrenamiento y test.
- **Referencias:** comprar y mantener, ponderación equitativa (1/N), mínima varianza y una
  estrategia aleatoria, simuladas con las mismas reglas que los agentes.
- **Estadística:** cinco semillas por configuración, prueba de rangos con signo de Wilcoxon y
  *bootstrap* por bloques móviles.

## Estructura del repositorio

```
configs/    Rejillas de experimentos (TOML), un archivo por experimento
scripts/    Puntos de entrada: descarga de datos, conjunto de datos, experimentos e informe
src/tfm/    Código de la librería: datos, variables, señales, entorno, experimentos, métricas y figuras
tests/      Pruebas con pytest
data/       Datos descargados y resultados (los crean los scripts; Git no los versiona)
```

## Instalación

El código necesita Python 3.12 o posterior. Se ha desarrollado y ejecutado con Python 3.15 en
macOS.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip install --group dev   # pytest y Ruff; requiere pip 25.1 o posterior
```

Los precios de la renta variable proceden de Tiingo, que exige un token de acceso gratuito.
Guárdalo en un archivo `.env` en la raíz del proyecto:

```
TIINGO_API_TOKEN=tu-token
```

Binance (a través de `ccxt`) y las API de Polymarket no necesitan clave.

## Reproducir los resultados

Los datos no se incluyen en el repositorio. Los scripts los descargan una sola vez y los guardan
en `data/`.

1. Descargar el panel de precios (la memoria usa datos hasta el 11 de diciembre de 2026):

   ```bash
   .venv/bin/python scripts/build_prices.py
   ```

2. Descargar los históricos de Polymarket y medir su cobertura:

   ```bash
   .venv/bin/python scripts/polymarket_coverage.py
   ```

3. Construir el conjunto de modelización (variables, señales y rendimientos):

   ```bash
   .venv/bin/python scripts/build_dataset.py
   ```

4. Ejecutar una rejilla de experimentos. Las ejecuciones que ya tienen resultados se omiten, de
   modo que una rejilla interrumpida puede reanudarse:

   ```bash
   .venv/bin/python scripts/run_experiments.py configs/main.toml --workers 6
   ```

5. Generar los cuadros y las figuras:

   ```bash
   .venv/bin/python scripts/build_report.py main bear2022
   ```

Los resultados se guardan en `data/results/<experimento>/`: un CSV y un JSON por ejecución en
`runs/`, las referencias en `baselines/`, el consumo energético en `emissions.csv` (CodeCarbon), y
los cuadros y las figuras en `report/`. Las figuras se generan en inglés; con `--lang es` se
obtiene también su versión en español.

Para comprobar que todo funciona antes de una ejecución larga, se puede usar la rejilla reducida
`smoke`:

```bash
.venv/bin/python scripts/run_experiments.py configs/smoke.toml
```

## Experimentos

| Configuración | Ejecuciones | Propósito |
|---|---|---|
| `main.toml` | 480 | PPO y SAC, tres recompensas, con y sin señales, ocho tramos trimestrales (2025-2026) |
| `bear2022.toml` | 120 | Agentes solo con precios en el mercado bajista de 2022 |
| `abl_fomc.toml`, `abl_fomc_sac.toml` | 240 | Solo las señales de la Reserva Federal |
| `abl_crypto.toml`, `abl_crypto_sac.toml` | 240 | Solo las señales de los criptoactivos |
| `kappa005.toml`, `kappa025.toml` | 480 | Sensibilidad a la velocidad del ajuste parcial |
| `ppo1m.toml` | 80 | PPO con un presupuesto de entrenamiento de 1.000.000 de pasos |
| `calibration.toml` | 12 | Calibración del presupuesto de entrenamiento: curvas de aprendizaje y tiempos |
| `smoke.toml` | 4 | Comprobación rápida de principio a fin |

## Notas sobre el cómputo

Todos los experimentos se ejecutaron en la CPU de un portátil (Apple M1 Pro), con seis procesos
en paralelo y un hilo de PyTorch por proceso; los 1.640 entrenamientos sumaron unas 61 horas de
CPU. Con redes tan pequeñas, la CPU es más rápida que una GPU, y los planes gratuitos de Google
Colab y Kaggle fueron entre 8 y 11 veces más lentos por entrenamiento que el portátil. Las
ejecuciones en otro hardware no son idénticas bit a bit, por las diferencias de coma flotante
entre máquinas.

## Pruebas y linter

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

## Aviso

Este proyecto es una simulación histórica con fines de investigación. No constituye
asesoramiento financiero.

## Licencia

Pendiente de añadir.
