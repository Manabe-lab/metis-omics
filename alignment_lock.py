"""
alignment_lock.py - mutual exclusion for STAR / CellRanger

STAR and CellRanger use a lot of memory, so this prevents several
fastq2rna / fastq2chip / fastq2scrna jobs from running their alignment
step at the same time.

Usage:
    from alignment_lock import alignment_lock

    with alignment_lock(job_dir, update_status_func, logger):
        run_star_mapping(...)
"""

import os
import fcntl
import time
import logging
from datetime import datetime

LOCK_FILE = "/tmp/metis_alignment.lock"


class alignment_lock:
    """Exclusive lock for STAR/CellRanger (context manager).

    While waiting for the lock, status.json reports that the job is waiting.
    """

    def __init__(self, job_dir=None, update_status=None, logger=None):
        self.job_dir = job_dir
        self.update_status = update_status
        self.logger = logger or logging.getLogger(__name__)
        self._fd = None

    def __enter__(self):
        self._fd = open(LOCK_FILE, "w")

        # try without blocking
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.logger.info("Alignment lock acquired immediately")
        except (IOError, OSError):
            # another job is running -> wait
            self.logger.info("Alignment lock busy, waiting...")
            if self.update_status and self.job_dir:
                self.update_status(
                    self.job_dir,
                    step="Waiting for other alignment job to finish...",
                )
            fcntl.flock(self._fd, fcntl.LOCK_EX)  # blocking wait
            self.logger.info("Alignment lock acquired after waiting")

        # record information in the lock file
        self._fd.seek(0)
        self._fd.truncate()
        self._fd.write(f"pid={os.getpid()} job={self.job_dir} "
                       f"time={datetime.now().isoformat(timespec='seconds')}\n")
        self._fd.flush()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fd:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            self._fd.close()
            self._fd = None
            self.logger.info("Alignment lock released")
        return False
