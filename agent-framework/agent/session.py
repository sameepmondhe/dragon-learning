"""Sessions: a conversation outlives the runs inside it.

Po's spec (2026-12-02): a run belongs to a session. The session wraps every run's items and the working state; the
server mints its id (a uuid) on create; a manager gives it CRUD (create · get · update · delete), update stamping the
last-updated time; in memory for now, Postgres (or Mongo) to evaluate later behind the same interface.

The manager is abstract and async so a database-backed one replaces the dict without the agent changing. The dict
hands out copies, the way a database would: what a run adds reaches the store only when update() is called.
"""
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from .record import Item


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Session(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str | None = None
    items: list[Item] = []                    # every run's messages, tool calls and results, in order
    state: dict[str, Any] = {}                # working state that survives between runs (the budget's summary, …)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    def runs(self) -> list[str]:
        """The runs in this session, by execution_id, in order."""
        return list(dict.fromkeys(i.execution_id for i in self.items))


class BaseSessionManager(ABC):
    """CRUD for sessions. A subclass implements the four abstract methods and gets get_or_create for free."""

    @abstractmethod
    async def create(self, session_id: str | None = None, user_id: str | None = None) -> Session:
        """A new, empty session; a uuid when no id is given. An id already in use is an error."""

    @abstractmethod
    async def get(self, session_id: str) -> Session | None:
        """The stored session, or None."""

    @abstractmethod
    async def update(self, session: Session) -> Session:
        """Write the whole session back, stamping updated_at."""

    @abstractmethod
    async def delete(self, session_id: str) -> bool:
        """Forget a session: True if there was one."""

    async def get_or_create(self, session_id: str, user_id: str | None = None) -> Session:
        return await self.get(session_id) or await self.create(session_id, user_id)


class InMemorySessionManager(BaseSessionManager):
    """A dict: for development and checks. Every session is gone when the process ends."""

    def __init__(self):
        self._sessions: dict[str, Session] = {}

    async def create(self, session_id: str | None = None, user_id: str | None = None) -> Session:
        session = Session(user_id=user_id, **({"session_id": session_id} if session_id else {}))
        if session.session_id in self._sessions:
            raise ValueError(f"session {session.session_id} already exists")
        self._sessions[session.session_id] = session.model_copy(deep=True)
        return session

    async def get(self, session_id: str) -> Session | None:
        stored = self._sessions.get(session_id)
        return stored.model_copy(deep=True) if stored else None

    async def update(self, session: Session) -> Session:
        session.updated_at = _now()
        self._sessions[session.session_id] = session.model_copy(deep=True)
        return session

    async def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None
