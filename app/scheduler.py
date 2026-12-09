"""Programador de tareas: recolección, momios, predicción, liquidación y recalibración."""
import datetime as dt
import logging

from apscheduler.schedulers.background import BackgroundScheduler

from . import backtest, config, db, pipeline

log = logging.getLogger("scheduler")
_sched = None


def job_collect():
    try:
        pipeline.run_cycle(collect=True, odds=False)
        with db.session() as con:
            db.set_meta(con, "last_cycle", dt.datetime.utcnow().isoformat())
    except Exception:
        log.exception("fallo en recolección")


def job_odds():
    try:
        pipeline.run_cycle(collect=False, odds=True)
    except Exception:
        log.exception("fallo en momios")


def job_recalibrate():
    try:
        with db.session() as con:
            log.info("backtest: %s", backtest.run(con).get("consensus"))
    except Exception:
        log.exception("fallo en recalibración")


def start():
    global _sched
    if _sched:
        return _sched
    _sched = BackgroundScheduler(timezone=config.TIMEZONE)
    now = dt.datetime.now()
    _sched.add_job(job_collect, "interval", minutes=config.COLLECT_EVERY_MIN, next_run_time=now)
    _sched.add_job(job_odds, "interval", hours=config.ODDS_REFRESH_HOURS,
                   next_run_time=now + dt.timedelta(minutes=2))
    _sched.add_job(job_recalibrate, "cron", hour=5, minute=10)   # todas las madrugadas
    _sched.start()
    log.info("programador iniciado")
    return _sched
