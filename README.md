# 📈 Polymarket Bayesian Quant Bot

<div align="center">

![Status](https://img.shields.io/badge/status-active-brightgreen)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![License](https://img.shields.io/badge/license-MIT-orange)
![Async](https://img.shields.io/badge/asyncio-concurrent-purple)

**Bot de trading algorítmico para Polymarket usando inferencia bayesiana y Order Flow de Binance**

</div>

---

## ¿Qué hace?

Lee el **Order Flow institucional de Binance** (Volume Delta) como evidencia empírica y aplica la **fórmula de actualización bayesiana** para revisar la probabilidad implícita de los mercados de predicción de Polymarket. Ejecuta órdenes solo cuando existe una ventaja estadística (edge) cuantificable, dimensionando la posición con el **Criterio de Kelly fraccionario**.

```
Escuchar → Calcular P(H|E) → Decidir → Ejecutar → Repetir
```

---

## La matemática central

### Fórmula de Bayes aplicada

```
P(H|E) = P(E|H) × P(H) / P(E)
```

| Símbolo | Significado en el sistema |
|---|---|
| `P(H)` | Precio actual de la acción en Polymarket (prior) |
| `P(E\|H)` | Probabilidad de ver este Order Flow si H es verdadero |
| `P(E)` | Normalizador = P(E\|H)·P(H) + P(E\|¬H)·P(¬H) |
| `P(H\|E)` | Probabilidad revisada tras observar el Order Flow |

### Evidencia (Order Flow)

El Volume Delta actual se convierte en z-score respecto a su distribución histórica:

```python
z = (volume_delta - μ_histórico) / σ_histórico
```

| z-score | Clasificación | Acción bayesiana |
|---|---|---|
| \|z\| ≥ 3σ | STRONG | Actualización fuerte del prior |
| \|z\| ≥ 2σ | MODERATE | Actualización moderada |
| \|z\| ≥ 1σ | WEAK | Actualización leve |
| \|z\| < 1σ | NOISE | Sin actualización |

### Criterio de Kelly (Position Sizing)

```
f* = (p×b - q) / b   →   usar f*/4 (quarter Kelly)
```

El bot nunca apuesta más del 25% del bankroll en una posición.

---

## Arquitectura

```
polymarket-bayesian-bot/
│
├── config.py          # Todos los parámetros en un lugar
├── data_fetcher.py    # WebSockets Polymarket + Binance / Simulador
├── logic.py           # Motor bayesiano + Kelly
├── executor.py        # Ejecución en Polygon / Simulador de P&L
├── main.py            # Bucle async: Escuchar→Calcular→Decidir→Ejecutar
│
├── requirements.txt
└── README.md
```

### Flujo de datos (asyncio)

```
┌─────────────────┐    Queue     ┌──────────────────────┐
│ data_ingestion  │ ──────────→  │ inference_execution  │
│ task            │              │ task                 │
│                 │              │                      │
│ MarketSimulator │              │ BayesianInference    │
│ (o API real)    │              │ → BayesianUpdate     │
└─────────────────┘              │ → SimulatedExecutor  │
                                 └──────────┬───────────┘
                                            │ Queue
                                 ┌──────────▼───────────┐
                                 │ stats_reporter_task  │
                                 │ (P&L, win rate, ROI) │
                                 └──────────────────────┘
```

---

## Instalación y ejecución

### Requisitos
- Python 3.11+
- pip

### Setup

```bash
# Clonar
git clone https://github.com/gutierrezriquelmebot/polymarket-bayesian-bot.git
cd polymarket-bayesian-bot

# Entorno virtual
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Instalar dependencias
pip install -r requirements.txt

# Ejecutar en modo simulación (sin API keys)
python main.py
```

### Output esperado

```
╔══════════════════════════════════════════════════════════════╗
║         POLYMARKET BAYESIAN QUANT BOT  v1.0                  ║
╚══════════════════════════════════════════════════════════════╝

  [14:23:01.412] #0001 │ P(H)=0.5200 → P(H|E)=0.5200 │ Edge=+0.0000 │ z=+0.31σ │ Signal=NOISE/NEUTRAL
  [14:23:02.918] #0002 │ P(H)=0.5183 → P(H|E)=0.6103 │ Edge=+0.0920 │ z=+2.61σ │ Signal=MODERATE/BULLISH

  🔔 ORDEN EJECUTADA │ ▲ LONG │ posterior=0.6103 │ Kelly=0.041 │ P&L=+3.82
```

---

## Parámetros configurables (`config.py`)

| Parámetro | Default | Descripción |
|---|---|---|
| `sigma_threshold` | 2.0 | σ mínimo para activar señal bayesiana |
| `long_threshold` | 0.08 | Edge mínimo para orden Long |
| `short_threshold` | 0.12 | Edge mínimo para orden Short |
| `max_kelly_fraction` | 0.25 | Máximo del bankroll por trade |
| `tick_interval_seconds` | 1.5 | Frecuencia de muestreo |
| `initial_bankroll_usdc` | 1000 | Capital inicial simulado |

---

## Modo producción (LIVE)

Para operar con dinero real necesitas:

1. Fondos en **USDC en la red Polygon**
2. **API Key de Polymarket** (console.polymarket.com)
3. **Nodo RPC rápido** (Alchemy o QuickNode recomendado)

```bash
# Configurar variables de entorno (NUNCA hardcodear en el código)
export POLYMARKET_API_KEY='tu-api-key'
export POLYMARKET_PRIVATE_KEY='0x...'
export POLYGON_RPC_URL='https://polygon-mainnet.g.alchemy.com/v2/TU_KEY'
```

Luego en `config.py` cambiar `"simulation_mode": False`.

> ⚠️ **Advertencia**: el trading algorítmico conlleva riesgo de pérdida de capital. Este proyecto es educativo y de portafolio.

---

## Contexto académico

Desarrollado como proyecto de portafolio en **Ingeniería Civil Industrial — UCSC**.

Conceptos aplicados:
- **Estadística bayesiana**: actualización de creencias con evidencia empírica
- **Microestructura de mercado**: Order Flow, Volume Delta, spreads
- **Programación concurrente**: asyncio, tasks, queues, eventos
- **Gestión de riesgo**: Criterio de Kelly fraccionario
- **Seguridad en finanzas**: manejo de claves privadas vía variables de entorno

---

## Autor

**Emilio Gutiérrez Riquelme**  
Estudiante de último año — Ingeniería Civil Industrial  
Universidad Católica de la Santísima Concepción (UCSC)

[![GitHub](https://img.shields.io/badge/GitHub-gutierrezriquelmebot-black?logo=github)](https://github.com/gutierrezriquelmebot)

---

## Licencia

MIT — libre para usar, modificar y distribuir con atribución.
