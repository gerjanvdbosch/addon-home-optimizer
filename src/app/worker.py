import logging
import signal
import sys
from datetime import UTC, datetime
from multiprocessing import get_context
from multiprocessing.context import SpawnProcess
from queue import Queue
from threading import Lock, Thread

from domain.jobs import Job, JobType, WorkerState

# The longest a job may run (s) before it is taken to hang and ended, so the
# jobs behind it go on. On the Pi a plan takes up to 5 minutes and the nightly
# calibration about 14; both get about three times that or more.
JOB_TIMEOUT_S = 15 * 60
MODEL_JOB_TIMEOUT_S = 60 * 60
MODEL_JOBS = (JobType.CALIBRATE, JobType.VALIDATE)


class Worker:
    """Runs queued jobs one at a time, each in its own process.

    A job's process builds the container and exits when the job is done, so the
    modelling libraries (~250 MB) and whatever the job loaded are returned to
    the operating system - a long-lived worker kept all of it, since the
    allocator rarely hands freed memory back. Queueing is a thread of the web
    process (a daemon process may not start processes of its own).

    Jobs are spawned, not forked: the web process runs several threads, and a
    fork copies any lock another thread holds at that moment (e.g. logging's),
    which can hang the job - and with it the queue - for good.
    """

    def __init__(self):
        self.queue: Queue[Job | None] = Queue()
        self.thread: Thread | None = None
        self.process: SpawnProcess | None = None
        self.jobs: dict[str, dict] = {}
        # Guards stopping against a job being started at the same moment, so
        # stop() never misses the process it has to end.
        self.lock = Lock()
        self.stopping = False

    def start(self):
        if self.thread and self.thread.is_alive():
            return

        self.thread = Thread(target=self._run, daemon=True)

        self.thread.start()

    def submit(self, job: Job):
        self.jobs[job.id] = {
            "id": job.id,
            "type": job.type.value,
            "state": WorkerState.QUEUED,
            "created_at": datetime.now(UTC).isoformat(),
        }

        logging.info(
            "Job queued: id=%s type=%s",
            job.id[:6],
            job.type.value,
        )

        self.queue.put(job)

    def stop(self):
        if not self.thread:
            return

        with self.lock:
            self.stopping = True
            process = self.process

        self.queue.put(None)

        if process and process.is_alive():
            self._end(process)

        self.thread.join(timeout=10)

    @staticmethod
    def _end(process: SpawnProcess):
        process.terminate()
        # The job handles the SIGTERM between Python steps, so a HiGHS solve
        # finishes first; kill it within the supervisor's 10 s stop timeout
        # instead.
        process.join(timeout=5)

        if process.is_alive():
            process.kill()
            process.join()

    def _run(self):
        logging.info("Worker started")

        while True:
            job = self.queue.get()

            if job is None:
                break

            try:
                with self.lock:
                    # Jobs still queued when the add-on stops are dropped: a
                    # started one would only be terminated again.
                    if self.stopping:
                        break

                    self.jobs[job.id]["state"] = WorkerState.RUNNING

                    logging.info(
                        "Job started: id=%s type=%s",
                        job.id[:6],
                        job.type.value,
                    )

                    self.process = get_context("spawn").Process(
                        target=run_job, args=(job,), daemon=True
                    )
                    self.process.start()

                timeout = (
                    MODEL_JOB_TIMEOUT_S if job.type in MODEL_JOBS else JOB_TIMEOUT_S
                )
                self.process.join(timeout=timeout)

                if self.process.is_alive():
                    logging.error(
                        "Job hangs, ended after %d s: id=%s type=%s",
                        timeout,
                        job.id[:6],
                        job.type.value,
                    )
                    self._end(self.process)

                if self.process.exitcode == 0:
                    logging.info(
                        "Job completed: id=%s type=%s",
                        job.id[:6],
                        job.type.value,
                    )
                else:
                    logging.error(
                        "Job failed: id=%s type=%s exit code=%s",
                        job.id[:6],
                        job.type.value,
                        self.process.exitcode,
                    )

            except Exception:
                logging.exception(
                    "Job failed: id=%s type=%s",
                    job.id[:6],
                    job.type.value,
                )

            finally:
                del self.jobs[job.id]

        logging.info("Worker stopped")


def run_job(job: Job):
    # Stopping the add-on terminates a running job. Leave through SystemExit,
    # not by dying on the signal, so multiprocessing's exit handlers unlink the
    # job's named semaphores (pyomo creates a Lock at import); otherwise the
    # resource tracker reports them as leaked at shutdown.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))

    # Imported here, in the job's process, so the web process never loads the
    # modelling libraries.
    from app.bootstrap import create_container

    try:
        execute(create_container(), job)
    except Exception:
        logging.exception("Job raised: id=%s type=%s", job.id[:6], job.type.value)
        sys.exit(1)


def execute(container, job: Job):
    match job.type:
        case JobType.CONFIG:
            container.config_repository.save(job.config)
        case JobType.UPDATE:
            container.state_manager.update()
        case JobType.CALIBRATE:
            container.identification.calibrate(job.config)
        case JobType.VALIDATE:
            container.identification.validate(job.config)
        case JobType.OPTIMIZE:
            container.optimization.run(job.config)
        case _:
            raise NotImplementedError(f"Unknown job type={job.type}")
