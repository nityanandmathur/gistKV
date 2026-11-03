"""nanovllm_voxcpm.engine.scheduler

This module implements the batching/scheduling policy for the inference runtime.

The scheduler owns two queues of :class:`~nanovllm_voxcpm.engine.sequence.Sequence`:
- ``waiting``: admitted requests that are not currently executing.
- ``running``: requests that have KV-cache allocated and participate in decode.

It is responsible for choosing *which* sequences run on the next engine step and
for enforcing resource limits:
- ``max_num_seqs``: maximum number of sequences per batch.
- ``max_num_batched_tokens``: maximum number of tokens computed in a prefill.
- KV-cache capacity: enforced via :class:`~nanovllm_voxcpm.engine.block_manager.BlockManager`.

Two-phase scheduling
--------------------
The scheduler operates in two modes (returned as ``is_prefill``):

1) Prefill phase (``is_prefill=True``)
   - Pull from ``waiting`` in FIFO order.
   - Admit a sequence only if:
     * batched tokens would not exceed ``max_num_batched_tokens``
     * :meth:`BlockManager.can_allocate` is true for the full prompt length.
   - Allocate KV blocks (:meth:`BlockManager.allocate`) and move the sequence to
     ``running``.
   - If prefix caching hits, ``Sequence.num_cached_tokens`` may be > 0, and only
     the remaining prompt tokens (uncached portion) count toward the batch.

2) Decode phase (``is_prefill=False``)
   - Round-robin over ``running``.
   - Before decoding one step for a sequence, ensure there is KV space for the
     *current last token* (see :meth:`BlockManager.can_append`).
   - If KV space is insufficient, preempt other sequences: move them back to
     ``waiting`` and free their blocks (:meth:`preempt`).
   - Once capacity is ensured, prepare KV bookkeeping for the step
     (:meth:`BlockManager.may_append`) and include the sequence in the decode batch.

Decode bookkeeping detail
-------------------------
The engine appends newly generated tokens during postprocessing (after the model
returns). Therefore, on the *next* decode step, the sequence already contains a
new "last token" whose KV state has not been written yet. ``may_append`` is
called before executing the decode step to ensure there is a physical KV slot
(possibly a new block) where that last token will be stored.

Concrete example: VoxCPM
------------------------
VoxCPM appends a newly generated latent patch as ``bytes`` into
``Sequence.token_ids`` in ``VoxCPMEngine.postprocess_seq``. On the next step,
the scheduler will:
- potentially allocate a new KV block if the new token starts a new block;
- then batch the sequence for decode so the runner can compute KV for that last
  latent patch and predict the next one.

Interaction with the engine loop
--------------------------------
The engine calls :meth:`Scheduler.schedule` once per step, then executes the
returned sequences via the model runner. Model-specific postprocessing sets
``seq.stoped`` when an EOS/stop condition is met, after which the engine calls
:meth:`Scheduler.finish` to deallocate KV resources and remove the request.
"""

import os
from collections import deque

from nanovllm_voxcpm.config import Config
from nanovllm_voxcpm.engine.sequence import Sequence, SequenceStatus
from nanovllm_voxcpm.engine.block_manager import BlockManager


class Scheduler:
    def __init__(self, config: Config, callbacks=None):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.callbacks = callbacks

        self._id_to_seq: dict[str, Sequence] = {}
        # GistKV: gist slots (GISTKV_GIST_CKPT), admission reservation (GISTKV_RESERVE=1).
        from nanovllm_voxcpm.engine.gist_pool import gist_enabled, num_gist_slots
        self.gist_enabled = gist_enabled()
        self._free_gist_slots = list(range(num_gist_slots(config.max_num_seqs) - 1, -1, -1)) if self.gist_enabled else []
        self.reserve = os.environ.get("GISTKV_RESERVE", "0") == "1"
        self.num_preemptions = 0

    @staticmethod
    def _max_blocks(seq: Sequence) -> int:
        return seq.max_blocks if seq.max_blocks > 0 else max(seq.num_blocks, len(seq.block_table))

    def _admissible(self, seq: Sequence) -> bool:
        """GistKV admission. Gist streams need a free gist slot. With reservation, a stream
        is admitted only if the pool can hold every running stream's MAXIMUM footprint
        plus its own, so decode never has to preempt (bounded streams have a small, exact
        maximum: sink + window + 1 blocks)."""
        if self.gist_enabled and seq.gist_eligible and not self._free_gist_slots:
            return False
        if self.reserve:
            outstanding = sum(max(0, self._max_blocks(r) - len(r.block_table)) for r in self.running)
            return len(self.block_manager.free_block_ids) - outstanding >= self._max_blocks(seq)
        return True

    def _release_gist(self, seq: Sequence):
        if seq.gist_slot >= 0:
            self._free_gist_slots.append(seq.gist_slot)
            seq.gist_slot = -1
        seq.gist_pending.clear()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self._id_to_seq[seq.seq_id] = seq
        if self.callbacks is not None:
            self.callbacks.on_seq_added(seq)

        self.waiting.append(seq)

    def cancel(self, seq_id: str):
        try:
            seq = self._id_to_seq.pop(seq_id)
        except KeyError:
            return

        self._release_gist(seq)
        self.block_manager.deallocate(seq)
        was_running = seq.status == SequenceStatus.RUNNING
        if seq.status == SequenceStatus.RUNNING:
            self.running.remove(seq)
        elif seq.status == SequenceStatus.WAITING:
            self.waiting.remove(seq)
        if self.callbacks is not None:
            self.callbacks.on_seq_removed(seq, was_running=was_running)
        return

    def schedule(self) -> tuple[list[Sequence], bool]:
        # prefill
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        deferred_waiting: deque[Sequence] = deque()
        waiting_len = len(self.waiting)
        for _ in range(waiting_len):
            if not self.waiting or num_seqs >= self.max_num_seqs:
                break
            seq = self.waiting.popleft()
            if (num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq)
                    or not self._admissible(seq)):
                self.waiting.appendleft(seq)
                break
            if self.callbacks is not None and not self.callbacks.can_schedule(self._running_adapter_ids(), seq):
                deferred_waiting.append(seq)
                continue
            self.block_manager.allocate(seq)
            if self.gist_enabled and seq.gist_eligible:
                seq.gist_slot = self._free_gist_slots.pop()   # reset by the runner at prefill
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            if self.callbacks is not None:
                self.callbacks.on_seq_running(seq)
            tokens_to_compute = len(seq) - seq.num_cached_tokens
            if tokens_to_compute > 0:
                num_seqs += 1
                scheduled_seqs.append(seq)
                num_batched_tokens += tokens_to_compute
        while deferred_waiting:
            self.waiting.appendleft(deferred_waiting.pop())

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                self.block_manager.evict_middle(seq)  # GistKV sink+window KV eviction
                scheduled_seqs.append(seq)
        self.running.extendleft(reversed(scheduled_seqs))
        import os as _os
        if _os.environ.get("GISTKV_LOG_BLOCKS") and scheduled_seqs:
            bm = self.block_manager
            total = len(bm.used_block_ids) + len(bm.free_block_ids)
            used = len(bm.used_block_ids)
            self._peak_used = max(getattr(self, "_peak_used", 0), used)
            print(f"[blocks] running={len(scheduled_seqs)} used={used}/{total} "
                  f"peak={self._peak_used} maxconc~{total // max(1, self._peak_used // max(1, len(scheduled_seqs)))} "
                  f"preemptions={self.num_preemptions}",
                  flush=True)
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        # GistKV: a preempted bounded stream is re-prefilled over its WHOLE history later
        # (full attention, all blocks); its gist slot is released and rebuilt from the
        # re-prefilled KV as blocks are evicted again. GISTKV_RESERVE=1 avoids this path.
        self.num_preemptions += 1
        if os.environ.get("GISTKV_STATS_FILE"):      # lets benchmarks count preemptions across processes
            with open(os.environ["GISTKV_STATS_FILE"], "a") as f:
                f.write(f"preempt {seq.seq_id} len={len(seq)}\n")
        self._release_gist(seq)
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
        if self.callbacks is not None:
            self.callbacks.on_seq_waiting(seq)

    def finish(self, seq: Sequence):
        seq.status = SequenceStatus.FINISHED
        self._release_gist(seq)
        self.block_manager.deallocate(seq)
        self.running.remove(seq)
        self._id_to_seq.pop(seq.seq_id)
        if self.callbacks is not None:
            self.callbacks.on_seq_removed(seq, was_running=True)

    def _running_adapter_ids(self) -> set[int]:
        return {seq.adapter_id for seq in self.running if seq.adapter_id is not None}
