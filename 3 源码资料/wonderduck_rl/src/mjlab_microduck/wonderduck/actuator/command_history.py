"""Actuator history without host decisions on device tensor values."""

import torch
from mjlab.utils.buffers import CircularBuffer, DelayBuffer


class CommandHistory(CircularBuffer):
    """Preserve history values while avoiding scalar synchronization.

    Delayed frames are read-only results; callers must not depend on aliasing
    the backing history. State and reset behavior belong to the base class.
    """

    def initialize_rows(self, data: torch.Tensor, batch_ids) -> None:
        """Seed a reset boundary frame without advancing the shared clock."""
        if data.shape[0] != self._batch_size:
            raise ValueError(f"Expected batch size {self._batch_size}, got {data.shape[0]}")
        data = data.to(self._device)
        if self._buffer is None:
            self._pointer = 0
            self._buffer = torch.zeros(
                (self._max_len, *data.shape), dtype=data.dtype, device=self._device
            )
        self._buffer[:, batch_ids] = data[batch_ids].unsqueeze(0)
        self._num_pushes[batch_ids] = 1

    def restore_rows(self, frames: torch.Tensor, batch_ids: torch.Tensor) -> None:
        """Restore oldest-to-newest frames without advancing other rows."""
        if frames.ndim < 2 or frames.shape[:2] != (len(batch_ids), self.max_length):
            raise ValueError("History must contain one complete frame sequence per row")
        frames = frames.to(self._device)
        if self._buffer is None:
            self._pointer = 0
            self._buffer = torch.zeros(
                (self.max_length, self._batch_size, *frames.shape[2:]),
                dtype=frames.dtype, device=self._device,
            )
        if frames.shape[2:] != self._buffer.shape[2:] or frames.dtype != self._buffer.dtype:
            raise ValueError("Restored history must match the existing frame shape and dtype")
        slots = (self._pointer + 1 + torch.arange(self.max_length, device=self._device)) % self.max_length
        self._buffer[slots[:, None], batch_ids[None]] = frames.transpose(0, 1)
        self._num_pushes[batch_ids] = self.max_length

    def append(self, data: torch.Tensor) -> None:
        if data.shape[0] != self._batch_size:
            raise ValueError(f"Expected batch size {self._batch_size}, got {data.shape[0]}")
        data = data.to(self._device)
        if self._buffer is None:
            self._pointer = -1
            self._buffer = torch.empty(
                (self._max_len, *data.shape), dtype=data.dtype, device=self._device
            )
        self._pointer = (self._pointer + 1) % self._max_len
        self._buffer[self._pointer] = data
        first = (self._num_pushes == 0).reshape(
            (1, self._batch_size) + (1,) * (data.ndim - 1)
        )
        torch.where(
            first, data.to(self._buffer.dtype).unsqueeze(0), self._buffer,
            out=self._buffer,
        )
        self._num_pushes += 1

    def __getitem__(self, key: torch.Tensor | int) -> torch.Tensor:
        if self._buffer is None:
            raise RuntimeError("Buffer not initialized. Call append() first.")
        if isinstance(key, int):
            key = torch.full((self._batch_size,), key, dtype=torch.long, device=self._device)
        else:
            if key.ndim == 0:
                key = key.expand(self._batch_size)
            key = key.to(device=self._device, dtype=torch.long)
        if key.numel() != self._batch_size:
            raise ValueError(f"Expected {self._batch_size} lags, got {key.numel()}")
        valid = torch.minimum(key, self._num_pushes.clamp_min(1) - 1).clamp_min(0)
        index = torch.remainder(self._pointer - valid, self._max_len)
        return self._buffer[index, self._all_indices]


class CommandDelay(DelayBuffer):
    """Keep upstream stochastic delay behavior with device-side history."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._buffer = CommandHistory(
            max_len=self.max_lag + 1, batch_size=self.batch_size, device=self.device
        )

    def initialize_rows(self, data: torch.Tensor, batch_ids) -> None:
        """Initialize reset commands, leaving lag sampling for physical steps."""
        self._buffer.initialize_rows(data, batch_ids)

    def restore_rows(self, frames: torch.Tensor, batch_ids: torch.Tensor) -> None:
        """Restore reset commands while preserving lag draws and phase offsets."""
        self._buffer.restore_rows(frames, batch_ids)
        self._step_count[batch_ids] = 0
