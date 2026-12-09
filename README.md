# NBA Predictor: modelos + lógica difusa + consenso + reto escalera

Sistema web que recolecta datos de la NBA automáticamente, ajusta varios modelos y los combina
con un motor de consenso. Publica en un tablero los pronósticos más confiables del día y sugiere
el paso del reto escalera (momio objetivo 1.30).

## Arquitectura

```
ESPN (calendario, resultados, box scores, titulares, lesiones, noticias) ─┐
The Odds API (ganador, hándicap, totales, props)                         ─┤→ SQLite
                                                                          │
APScheduler: recolecta cada 30 min · momios cada 4 h · recalibra a las 5:10 am
                                                                          ↓
Modelos ─ Elo con margen · Ratings O/D ridge · Eficiencia por posesión · Difuso (Mamdani)
        · Mercado sin margen · Proyección de jugadores (props)
                                                                          ↓
Consenso ─ pooling log-odds ponderado por Brier → calibración de Platt → acuerdo,
           prob. conservadora, valor (edge) → confianza difusa (0-100) → calificación A+…D
                                                                          ↓
Escalera ─ simples o combinadas de 2-3 (partidos distintos) con momio 1.24-1.40,
           prob. conservadora ≥ 80 %, confianza ≥ 50 y valor esperado ≥ 0. Si nada cumple, SALTAR.
                                                                          ↓
FastAPI + tablero web (http://localhost:8000)
```

| Archivo | Qué hace |
|---|---|
| `app/collectors/espn.py` | Calendario, marcadores, box scores de equipo y jugador, titulares, lesiones, noticias |
| `app/collectors/odds.py` | Momios decimales de The Odds API y emparejamiento con los partidos de ESPN |
| `app/features.py` | Descanso, back-to-back, forma reciente, impacto de lesiones por jugador |
| `app/models/stat_models.py` | Elo, ratings ofensivo/defensivo (ridge con decaimiento temporal), eficiencia ajustada por rival |
| `app/models/fuzzy.py` | Motor Mamdani propio: modelo difuso del partido y sistema difuso de confianza |
| `app/models/market_props.py` | Probabilidad del mercado sin margen y modelo de props (normal/Poisson) |
| `app/consensus.py` | Motor de consenso, pesos dinámicos y calibración |
| `app/backtest.py` | Validación walk-forward, curva de confiabilidad y ajuste de la pendiente difusa |
| `app/ladder.py` | Reto escalera: sugerencia, registro de pasos, liquidación, tabla de supervivencia |
| `app/api.py`, `app/static/index.html` | API y tablero interactivo |

## Puesta en marcha

1. Requisitos: Python 3.11+ (o Docker).
2. Consigue una clave gratuita en https://the-odds-api.com y copia `.env.example` como `.env` con tu clave.
3. Instala y carga histórico (recomendado: la temporada anterior y la actual, para calibrar):

```bash
pip install -r requirements.txt
python manage.py init
python manage.py backfill 2025-10-21 2026-04-13   # temporada 2025-26 (unos 30 min)
python manage.py backfill 2026-10-20 2026-12-08   # temporada actual
python manage.py backtest                          # aprende pesos y calibración
uvicorn app.api:app --host 0.0.0.0 --port 8000     # tablero + recolección automática
```

Con Docker: `docker compose up -d --build` y luego `docker compose exec nba python manage.py backfill ...`.

Para publicarlo en internet puedes usar Railway, Render, Fly.io o un VPS. Monta un volumen persistente
en `/app/data` y define las variables del `.env`.

**Demo sin conexión:** `python scripts/build_preview.py` genera una base simulada y `preview.html`.

## Publicarlo gratis en la web (GitHub Actions + GitHub Pages)

`.github/workflows/actualizar.yml` ejecuta el sistema cada 2 horas en los servidores de GitHub,
guarda la base en la rama `datos` y publica el tablero en `https://TU_USUARIO.github.io/NOMBRE_REPO/`.
En la versión web la escalera la juega el sistema solo (`AUTO_LADDER`) y nadie puede modificarla.

1. Crea un repositorio **público** y sube el proyecto (sin `.env`, `.venv` ni `data`).
2. Settings → Secrets and variables → Actions → New repository secret: `ODDS_API_KEY`.
3. Settings → Pages → Source: **GitHub Actions**.
4. Actions → "Actualizar predicciones" → **Run workflow**. La primera vez tarda ~40 min (descarga el histórico).

Nota: GitHub desactiva los workflows programados de repositorios públicos sin actividad en 60 días;
este workflow hace push a la rama `datos` en cada ejecución. Si alguna vez se pausa, se reactiva con un clic en Actions.

## Cómo leer el tablero

- **Prob. calibrada**: consenso de los modelos corregido con los resultados reales.
- **Conservadora**: la calibrada menos un castigo por desacuerdo entre modelos y por pocos datos. Es la que usa la escalera.
- **Valor**: `prob × momio − 1`. Si es positivo, el momio paga más de lo que el modelo estima justo.
- **Confianza (0-100)**: sale del sistema difuso que combina probabilidad, acuerdo, valor y calidad de datos.

## Reto escalera: expectativas realistas

Un momio de 1.30 implica cerca de 77 % de probabilidad. Aunque cada paso tenga un 82 % real,
la probabilidad de encadenar 5 pasos es de 37 % y la de 10 pasos, de 14 %. El módulo:
- elige el paso con la mayor probabilidad conservadora y exige valor esperado no negativo;
- evita combinar selecciones del mismo partido, porque están correlacionadas;
- recomienda **saltar el día** cuando nada cumple; saltar es lo que más protege la supervivencia;
- permite retirarte con el saldo acumulado en cualquier momento.

- evalúa explícitamente **combinadas de 2** (y de 3) de partidos distintos y muestra por qué cada opción cumple o no;
- usa **líneas alternativas de hándicap** de los favoritos más claros (p. ej. −3.5 a ~1.30) como selecciones simples.

Todos los umbrales se ajustan en `.env`. Presupuesto de créditos por defecto: momios cada 6 h (≈360/mes)
más líneas alternativas (≈90/mes); el sistema deja de pedir alternativas si quedan menos de 40 créditos.

## Mantenimiento y mejoras sugeridas

- Los pesos y la calibración se recalculan solos cada madrugada. Revisa la pestaña de modelos cada semana.
- Los endpoints de ESPN son públicos pero no oficiales: si cambian, ajusta `espn.py`.
- Cuota de The Odds API: 3 créditos por consulta de momios con 1 región (por defecto cada 6 h ≈ 360 créditos/mes). Con props activos se gasta 1 consulta por partido.
- Ideas de mejora: guardar la historia de momios para medir el CLV (si el momio se movió a tu favor),
  añadir minutos proyectados por titulares confirmados y probar un modelo de gradient boosting como sexto voto.

> Las predicciones son estimaciones probabilísticas, no garantías. Apuesta con responsabilidad y solo donde sea legal.
