"""Cloud execution timing, separate from request transfer and queue latency."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

def empty_timing():
    return dict(run_started_at=None,run_finished_at=None,run_seconds=None)

class CaseTiming:
    def __init__(self, directory):
        self.path=Path(directory)/'timing.json'
        self.value=empty_timing()
        self._start=None
        self.save()

    @staticmethod
    def now():
        return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_name('.timing.json.tmp')
        tmp.write_text(json.dumps(self.value,indent=2)+'\n')
        tmp.replace(self.path)

    def start(self):
        self._start=time.perf_counter()
        self.value['run_started_at']=self.now()
        self.save()

    def finish(self):
        if self._start is not None and self.value['run_finished_at'] is None:
            self.value.update(run_finished_at=self.now(),run_seconds=round(time.perf_counter()-self._start,6))
            self.save()
        return dict(self.value)

def read_timing(directory):
    try: return json.loads((Path(directory)/'timing.json').read_text())
    except FileNotFoundError: return empty_timing()
