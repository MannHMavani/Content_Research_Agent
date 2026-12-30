import asyncio
import time
import logging
from typing import AsyncGenerator, Dict, Set, Optional, Any

logger = logging.getLogger(__name__)

class IngestionProgressManager:
    """
    Thread-safe, in-memory asynchronous publish-subscribe hub for real-time
    ingestion progress events (Server-Sent Events).
    
    Zero database schema modifications required: all live progress updates
    and subscriber queues run purely in-memory with automatic TTL pruning.
    """
    def __init__(self):
        self._subscribers: Dict[int, Set[asyncio.Queue]] = {}
        self._latest_states: Dict[int, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def publish(
        self,
        task_id: int,
        stage: str,
        progress: int,
        message: str,
        status: str = "PROCESSING",
        **extra: Any
    ) -> None:
        """
        Publishes a progress update event for a given ingestion task.
        """
        event_data = {
            "task_id": task_id,
            "stage": stage,
            "progress": min(100, max(0, progress)),
            "message": message,
            "status": status,
            "timestamp": time.time(),
            **extra
        }

        async with self._lock:
            self._latest_states[task_id] = event_data
            queues = list(self._subscribers.get(task_id, set()))

        # Fan out to all active subscribers
        for queue in queues:
            try:
                queue.put_nowait(event_data)
            except Exception as e:
                logger.debug(f"Failed to deliver progress event to subscriber for task {task_id}: {e}")

        # Prune stale completed tasks inline under the lock (bounded, no orphaned tasks)
        if len(self._latest_states) > 100:
            now = time.time()
            async with self._lock:
                stale_keys = [
                    tid for tid, state in self._latest_states.items()
                    if now - state.get("timestamp", 0) > 900
                    and state.get("status") in ("COMPLETED", "FAILED")
                ]
                for tid in stale_keys:
                    del self._latest_states[tid]
                # Hard cap memory if >500 terminal entries accumulate inside TTL
                if len(self._latest_states) > 500:
                    completed_sorted = sorted(
                        (
                            (state.get("timestamp", 0), tid)
                            for tid, state in self._latest_states.items()
                            if state.get("status") in ("COMPLETED", "FAILED")
                        )
                    )
                    for _, tid in completed_sorted[: len(self._latest_states) - 500]:
                        del self._latest_states[tid]

    async def subscribe(self, task_id: int) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Subscribes to progress events for a task. Yields events as they occur
        and gracefully closes when the task reaches COMPLETED or FAILED status.
        """
        queue: asyncio.Queue = asyncio.Queue()

        async with self._lock:
            if task_id not in self._subscribers:
                self._subscribers[task_id] = set()
            self._subscribers[task_id].add(queue)
            initial_state = self._latest_states.get(task_id)

        # Send latest known state immediately if available
        if initial_state:
            yield initial_state
            if initial_state.get("status") in ("COMPLETED", "FAILED"):
                await self._unsubscribe(task_id, queue)
                return

        max_idle_heartbeats = 24  # ~6 minutes max idle stream before clean close
        idle_heartbeats = 0
        try:
            while True:
                try:
                    # 15s timeout yields heartbeat to keep SSE connection alive through proxies
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    idle_heartbeats = 0
                    yield event
                    if event.get("status") in ("COMPLETED", "FAILED"):
                        break
                except asyncio.TimeoutError:
                    idle_heartbeats += 1
                    if idle_heartbeats >= max_idle_heartbeats:
                        logger.info("Closing idle SSE subscription for task %s after %s heartbeats", task_id, idle_heartbeats)
                        break
                    # Yield heartbeat event
                    yield {"task_id": task_id, "stage": "HEARTBEAT", "progress": -1, "message": "ping", "status": "HEARTBEAT"}
        finally:
            await self._unsubscribe(task_id, queue)

    async def _unsubscribe(self, task_id: int, queue: asyncio.Queue) -> None:
        """Removes a subscriber queue."""
        async with self._lock:
            if task_id in self._subscribers:
                self._subscribers[task_id].discard(queue)
                if not self._subscribers[task_id]:
                    del self._subscribers[task_id]

    async def get_latest_state(self, task_id: int) -> Optional[Dict[str, Any]]:
        """Returns the most recent progress event for a task if cached."""
        async with self._lock:
            return self._latest_states.get(task_id)

    async def _prune_stale_tasks(self) -> None:
        """Prunes cached task states older than 15 minutes."""
        now = time.time()
        async with self._lock:
            stale_keys = [
                tid for tid, state in self._latest_states.items()
                if now - state.get("timestamp", 0) > 900
            ]
            for tid in stale_keys:
                del self._latest_states[tid]

# Global singleton instance
progress_manager = IngestionProgressManager()
